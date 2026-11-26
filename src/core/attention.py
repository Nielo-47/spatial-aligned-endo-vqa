import torch


def get_critical_attention_heads_mask(head_attns, visual_start, visual_end, context_end, top_r: int | None = None):
    L, H, _ = head_attns.shape
    total_heads = L * H

    # OPTIMIZATION: If top_r is None (or asks for all heads), skip calculations
    # and return a mask of all 1s immediately.
    if top_r is None or top_r >= total_heads:
        selected_heads_mask = torch.ones((L, H, 1), dtype=head_attns.dtype, device=head_attns.device)
        return selected_heads_mask, total_heads

    # 1. Attention allocated to visual tokens
    visual_attn_sum = head_attns[:, :, visual_start:visual_end].sum(dim=-1)

    # 2. Attention allocated to all context tokens (prompt + visual)
    total_context_attn_sum = head_attns[:, :, :context_end].sum(dim=-1)

    # 3. Calculate r_{lh} (proportion of attention on visual vs text-context)
    r_lh = visual_attn_sum / (total_context_attn_sum + 1e-8)

    # 4. Select Top-R "Visually-Critical" Heads
    r_lh_flat = r_lh.view(-1)

    # We already checked for None above, so top_r is guaranteed to be an integer here
    actual_r = min(top_r, total_heads)
    _, top_r_indices = torch.topk(r_lh_flat, actual_r)

    # 5. Create the binary indicator mask I_{lh}
    selected_heads_mask = torch.zeros_like(r_lh_flat)
    selected_heads_mask[top_r_indices] = 1.0
    selected_heads_mask = selected_heads_mask.view(L, H, 1)

    return selected_heads_mask, actual_r


def extract_training_heatmap(outputs, inputs, processor, top_r=None, verbose=True):
    """
    Extracts, slices, averages, and normalizes the attention weights
    from the model outputs to create a 2D spatial heatmap.
    Searches all layers globally using a memory-efficient reduction.
    """
    if verbose:
        print(f"\n--- Extracting Attention Heatmap ---")
        print(f"Input IDs shape: {inputs['input_ids'].shape}")
        print(f"Total attention layers available: {len(outputs.attentions)}")

    cpu_input_ids = inputs["input_ids"][0].cpu()

    # 1. Find Image Tokens
    image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    image_mask = cpu_input_ids == image_token_id
    image_indices = image_mask.nonzero(as_tuple=True)[0]

    start_idx = image_indices[0].item()
    end_idx = image_indices[-1].item() + 1

    # 2. Find Answer Tokens
    im_start_token_id = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_token_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")

    im_start_mask = cpu_input_ids == im_start_token_id
    im_end_mask = cpu_input_ids == im_end_token_id
    special_mask = image_mask | im_start_mask | im_end_mask

    # Find assistant turn start
    assistant_start = (cpu_input_ids == im_start_token_id).nonzero()[-1].item() + 2

    answer_rows_mask = torch.zeros(len(cpu_input_ids), dtype=torch.bool)
    answer_rows_mask[assistant_start:] = True
    answer_rows_mask = answer_rows_mask & (~special_mask)
    answer_rows_mask = answer_rows_mask.to(outputs.attentions[0].device)

    # 3. Memory-Efficient Layer-by-Layer Reduction
    # We reduce the massive N x N matrices BEFORE stacking them to prevent OOM
    head_attns_list = []

    for layer_attn in outputs.attentions:
        # layer_attn shape: [batch=1, H, seq_len, seq_len]
        attn = layer_attn[0]

        # Slice only the rows where the assistant is answering
        # answer_attn shape: [H, num_answer_tokens, seq_len]
        answer_attn = attn[:, answer_rows_mask, :]

        # Average across the answer tokens to get the 1D attention distribution per head
        # head_attn shape: [H, seq_len]
        head_attn = answer_attn.mean(dim=1)

        head_attns_list.append(head_attn)

    # Stack the condensed layers. Shape: [L, H, seq_len]
    all_head_attns = torch.stack(head_attns_list, dim=0)

    # 4. Global A3TUNE Visually-Critical Head Selection
    selected_heads_mask, actual_r = get_critical_attention_heads_mask(
        head_attns=all_head_attns,
        visual_start=start_idx,
        visual_end=end_idx,
        context_end=assistant_start,
        top_r=top_r,
    )

    if verbose:
        print(f"\n[Step 4] Global Head Selection:")
        print(f"  Target Top-R: {top_r} out of {all_head_attns.shape[0] * all_head_attns.shape[1]} total heads.")
        print(f"  Actual selected heads: {actual_r}")

    # 5. Apply Mask and Average ONLY the Selected Heads
    visual_attns = all_head_attns[:, :, start_idx:end_idx]
    heatmap_1d = (visual_attns * selected_heads_mask).sum(dim=(0, 1)) / actual_r

    # 6. Reshape and Normalize
    t, h, w = inputs["image_grid_thw"][0].tolist()
    token_h, token_w = h // 2, w // 2

    h_min, h_max = heatmap_1d.min(), heatmap_1d.max()
    heatmap_norm = (heatmap_1d - h_min) / (h_max - h_min + 1e-8)
    heatmap_2d = heatmap_norm.view(token_h, token_w)

    return heatmap_2d


def extract_inference_heatmap(attentions, start_idx, end_idx, token_h, token_w, use_all_layers=True):
    n_layers = len(attentions[0])
    layer_indices = range(n_layers) if use_all_layers else range(-4, 0)

    step_maps = []
    # SKIP attentions[0] (the prefill step) to only track generated text grounding
    for step_attns in attentions[1:]:
        layer_stack = torch.stack([step_attns[l] for l in layer_indices], dim=0)

        # Shape is [layers, batch=1, heads, queries=1, seq_len]
        # Average across layers, batch, and heads, leaving [1, seq_len]
        avg_attn = layer_stack.mean(dim=[0, 1, 2])

        # Squeeze the query dimension to get 1D array of size seq_len
        avg_attn = avg_attn.squeeze(0)

        # Extract only the attention targeted at the image tokens
        img_attn = avg_attn[start_idx:end_idx]
        step_maps.append(img_attn)

    # Average the attention across all generated decoding steps
    heatmap_1d = torch.stack(step_maps, dim=0).mean(dim=0)

    if heatmap_1d.shape[0] != token_h * token_w:
        raise ValueError(f"Shape mismatch: Extracted {heatmap_1d.shape[0]} tokens, expected {token_h * token_w}.")

    h_min, h_max = heatmap_1d.min(), heatmap_1d.max()
    heatmap_norm = (heatmap_1d - h_min) / (h_max - h_min + 1e-8)
    return heatmap_norm.view(token_h, token_w).cpu().float().numpy()
