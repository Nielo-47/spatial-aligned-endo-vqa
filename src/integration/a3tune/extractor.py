import argparse
import hashlib
import json
import os
import sys

import numpy as np

from .geometry import *
from .settings import *

def _parse_extract_args(argv):
    parser = argparse.ArgumentParser(prog="13_a3tune.py --extract")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--model-path", default="microsoft/llava-med-v1.5-mistral-7b")
    parser.add_argument("--peft-path", default=None)
    parser.add_argument("--conv-mode", default=EXTRACT_CONV_MODE)
    parser.add_argument("--lora-r", type=int, default=EXTRACT_LORA_R)
    parser.add_argument("--lora-alpha", type=int, default=EXTRACT_LORA_ALPHA)
    parser.add_argument("--q-expert-num", type=int, default=EXTRACT_Q_EXPERTS)
    parser.add_argument("--k-expert-num", type=int, default=EXTRACT_K_EXPERTS)
    parser.add_argument(
        "--dense-moe",
        type=lambda v: v.lower() in ("1", "true", "yes"),
        default=EXTRACT_DENSE_MOE,
    )
    parser.add_argument("--top-heads", type=int, default=EXTRACT_TOP_HEADS)
    parser.add_argument("--grid", type=int, default=EXTRACT_GRID)
    parser.add_argument("--max-new-tokens", type=int, default=EXTRACT_MAX_NEW_TOKENS)
    parser.add_argument(
        "--do-sample",
        type=lambda v: v.lower() in ("1", "true", "yes"),
        default=EXTRACT_DO_SAMPLE,
    )
    parser.add_argument("--temperature", type=float, default=EXTRACT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=EXTRACT_TOP_P)
    parser.add_argument("--num-beams", type=int, default=EXTRACT_NUM_BEAMS)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default=EXTRACT_DTYPE)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args(argv)

def _file_sha1(image_path: str, question: str) -> str:
    with open(image_path, "rb") as handle:
        digest = hashlib.sha1(handle.read())
    digest.update(b"\x00")
    digest.update(question.encode("utf-8"))
    return digest.hexdigest()

def _load_a3tune_model(args):
    import torch
    from llava.model.builder import load_pretrained_model
    from llava.model.moe_llava import LoRA_MOE_QK, LoRA_MOE_QK_old
    from llava.utils import disable_torch_init

    disable_torch_init()
    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.model_path, None, "mistral_llava_med_1.5", peft_path=args.peft_path
    )
    # Upstream model_vqa.py evaluates the merged checkpoint in fp16, even
    # though training is bf16. The saved MoE tensors are bf16; build/load those
    # modules in bf16 (with the equality check below), then cast the complete
    # model to the requested eval dtype.
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16

    peft_path = args.peft_path
    if peft_path is None or len(str(peft_path)) <= 4:
        return tokenizer, model.to(dtype), image_processor

    from peft import PeftModel

    print(f"Loading LoRA weights from {peft_path}")
    model = PeftModel.from_pretrained(model, peft_path)
    print("Merging weights")
    model = model.merge_and_unload()

    moe_state_dict = torch.load(
        os.path.join(peft_path, "non_lora_trainables.bin"), map_location="cuda"
    )
    if len(moe_state_dict.keys()) > 32:
        print("load MoE parameters!")
        for i in range(len(model.base_model.layers)):
            original_q = model.base_model.layers[i].self_attn.q_proj
            model.base_model.layers[i].self_attn.q_proj = LoRA_MOE_QK(
                args=None, lora_rank=args.lora_r, lora_alpha=args.lora_alpha,
                num_experts=args.q_expert_num, original_module=original_q,
                dense_moe=args.dense_moe,
            ).bfloat16()
            original_k = model.base_model.layers[i].self_attn.k_proj
            model.base_model.layers[i].self_attn.k_proj = LoRA_MOE_QK_old(
                args=None, lora_rank=args.lora_r, lora_alpha=args.lora_alpha,
                num_experts=args.k_expert_num, top_moe_experts=1,
                original_module=original_k,
            ).bfloat16()

        new_state_dict = {}
        for key, value in moe_state_dict.items():
            new_key = key.replace("base_model.model", "")
            if new_key.startswith("."):
                new_key = new_key[1:]
            new_state_dict[new_key] = value.to("cuda")
        missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
        model = model.to("cuda")
        for key in new_state_dict.keys():
            assert torch.equal(
                model.state_dict()[key], new_state_dict[key]
            ), f"Mismatch in {key}"
        model = model.to(dtype)
        _write_load_report(missing, unexpected)
        print(f"Subset loaded successfully ({args.dtype}).")
    elif len(moe_state_dict.keys()) > 1:
        new_state_dict = {}
        for key, value in moe_state_dict.items():
            new_key = key.replace("base_model.model", "")
            if new_key.startswith("."):
                new_key = new_key[1:]
            new_state_dict[new_key] = value.to("cuda")
        missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
        model = model.to("cuda").to(dtype)
        _write_load_report(missing, unexpected)

    return tokenizer, model, image_processor

def _write_load_report(missing, unexpected) -> None:
    report = {"missing": list(missing), "unexpected": list(unexpected)}
    path = os.path.join(OUTPUTS_DIR, "checkpoint_load_report.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(report, handle, indent=2)
    print(f"checkpoint load: {len(missing)} missing, {len(unexpected)} unexpected -> {path}")

def _build_a3tune_prompt(tokenizer, model, question, conv_mode):
    from llava.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN
    from llava.conversation import conv_templates

    qs = question.replace(DEFAULT_IMAGE_TOKEN, "").strip()
    if model.config.mm_use_im_start_end:
        qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
    else:
        qs = DEFAULT_IMAGE_TOKEN + "\n" + qs
    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()

def _grounding_from_attentions(attentions, image_start_index, image_length, text_start, top_heads, grid):
    """Their calculate_top_attention_loss recipe, adapted for one answer-conditioned forward.

    ``text_start`` is the first row after the expanded image block
    (``image_start_index + image_length``); it covers the question and answer
    tokens, matching the slice used by A3Tune's training loss. It must be an
    expanded-sequence index, not the prompt length before the image placeholder
    is replaced by 576 visual tokens.
    """
    import torch

    all_attention_maps = torch.cat(attentions, dim=0)  # [L, H, seq, seq]
    seq_len = all_attention_maps.shape[-1]
    image_end = image_start_index + image_length
    assert seq_len > text_start, (
        f"sequence length {seq_len} does not cover text start {text_start}"
    )
    assert text_start >= image_end, (
        f"text start {text_start} is inside the image block "
        f"[{image_start_index}, {image_end}); use expanded-sequence indices"
    )
    assert seq_len >= image_end, (
        f"sequence length {seq_len} does not cover image tokens [{image_start_index}, {image_end})"
    )

    visual = all_attention_maps[:, :, text_start:, image_start_index:image_end].sum(dim=(-1, -2))
    total = all_attention_maps[:, :, text_start:, :].sum(dim=(-1, -2))
    ratios = visual / (total + 1e-8)  # [L, H]

    num_layers, num_heads = ratios.shape
    top_k = min(top_heads, num_layers * num_heads)
    top_idx = torch.topk(ratios.reshape(-1), top_k).indices
    head_attn_map = all_attention_maps[top_idx // num_heads, top_idx % num_heads].mean(0)
    grounding = head_attn_map[text_start:, image_start_index:image_end]  # [text, image_length]
    assert grounding.shape[0] > 0, "no generated text tokens to attend over"
    heatmap = grounding.mean(0).to(torch.float32).cpu().numpy()
    assert heatmap.shape[0] == grid * grid, (
        f"grounding map has {heatmap.shape[0]} tokens, expected {grid * grid} "
        f"({grid}x{grid}); image_length/GROUNDING_GRID are inconsistent"
    )
    return heatmap.reshape(grid, grid)

def _run_extraction(argv) -> None:
    args = _parse_extract_args(argv)

    import torch
    from PIL import Image
    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.mm_utils import process_images, tokenizer_image_token

    os.makedirs(args.cache_dir, exist_ok=True)
    answers_path = os.path.join(args.cache_dir, "answers.json")
    answers = {}
    if os.path.exists(answers_path):
        with open(answers_path) as handle:
            answers = json.load(handle)

    tokenizer, model, image_processor = _load_a3tune_model(args)
    model.eval()
    expected_dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    assert next(model.parameters()).dtype == expected_dtype, (
        f"A3Tune extraction requested {args.dtype}, but the model is "
        f"{next(model.parameters()).dtype}"
    )
    background = _image_background(image_processor)
    assert getattr(model.config, "image_aspect_ratio", None) == "pad", (
        "extraction assumes image_aspect_ratio='pad' to match training"
    )

    _validate_dataset_example(tokenizer, image_processor)

    with open(args.manifest) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    meta = {}
    for index, row in enumerate(rows):
        key = _file_sha1(row["image_path"], row["question"])
        heatmap_path = os.path.join(args.cache_dir, f"{key}.npy")
        if os.path.exists(heatmap_path) and key in answers:
            continue

        prompt_question = row.get("prompt_question", row["question"])
        prompt = _build_a3tune_prompt(
            tokenizer, model, prompt_question, args.conv_mode
        )
        input_ids = tokenizer_image_token(
            prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).cuda()

        image = Image.open(row["image_path"]).convert("RGB")
        square_image, _, geom = _letterbox(image, Image.new("L", image.size, 0), background)

        image_tensor = process_images([square_image], image_processor, model.config)[0]
        images = image_tensor.unsqueeze(0).to(model.dtype).cuda()

        image_start_index, image_length = _image_token_span(input_ids, IMAGE_TOKEN_INDEX)
        # The attention tensor is on the expanded sequence: the single image
        # placeholder becomes `image_length` tokens. Start at the end of that
        # block, exactly like calculate_top_attention_loss's `batch_start`.
        text_start = image_start_index + image_length

        with torch.inference_mode():
            # `input_ids` must be passed: the wrapper builds the multimodal
            # embeddings from it (llava_arch.prepare_inputs_labels_for_multimodal
            # dereferences input_ids.shape). Only its internal super().generate()
            # call drops input_ids and works from inputs_embeds, which is why the
            # returned sequence starts with a dummy BOS instead of the prompt.
            output_ids = model.generate(
                input_ids,
                images=images,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
            )
            # This fork's vendored generate() (transformers 4.37-era) receives only
            # `inputs_embeds`, so it seeds a one-token dummy prefix ([[bos]]) before
            # decoding and returns [dummy] + [answer]. The continuation is the tail
            # after that sentinel. Guard the off-by-one: drop column 0 iff it is the
            # dummy bos; otherwise assume generate already returned only the answer.
            answer_ids = output_ids
            if answer_ids.shape[1] and answer_ids[0, 0].item() == tokenizer.bos_token_id:
                answer_ids = answer_ids[:, 1:]
            assert answer_ids.shape[1] > 0, "generate produced no answer tokens"
            answer = tokenizer.batch_decode(
                answer_ids, skip_special_tokens=True
            )[0].strip()

            combined_ids = torch.cat([input_ids, answer_ids], dim=1)
            answer_start = input_ids.shape[1]

            outputs = model(
                input_ids=combined_ids,
                attention_mask=torch.ones_like(combined_ids),
                images=images,
                output_attentions=True,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            )

        grounding = _grounding_from_attentions(
            outputs.attentions, image_start_index, image_length, text_start,
            args.top_heads, args.grid,
        )
        heatmap = _unpad_heatmap(grounding, geom)

        np.save(heatmap_path, heatmap.astype(np.float32))
        answers[key] = answer
        meta[key] = {
            "image_start_index": int(image_start_index),
            "image_length": int(image_length),
            "text_start": int(text_start),
            "answer_start": int(answer_start),
            "grid": int(args.grid),
            "geometry": geom,
            "prompt": prompt,
            "answer": answer,
            "dataset_question": row["question"],
            "model_path": args.model_path,
            "peft_path": args.peft_path,
            "conv_mode": args.conv_mode,
            "dense_moe": bool(args.dense_moe),
            "top_heads": int(args.top_heads),
            "max_new_tokens": int(args.max_new_tokens),
            "do_sample": bool(args.do_sample),
            "temperature": float(args.temperature),
            "top_p": args.top_p,
            "num_beams": int(args.num_beams),
            "dtype": args.dtype,
        }
        with open(answers_path, "w") as handle:
            json.dump(answers, handle)
        with open(os.path.join(args.cache_dir, "extraction_meta.json"), "w") as handle:
            json.dump(meta, handle)
        print(f"  [{index + 1}/{len(rows)}] {os.path.basename(row['image_path'])} -> {answer!r}")

def _image_token_span(input_ids, image_token_index):
    """Derive (start, length) of the visual token block from the expanded ids."""
    positions = (input_ids[0] == image_token_index).nonzero(as_tuple=True)[0]
    assert positions.numel() == 1, (
        f"expected exactly one image placeholder before expansion, got {positions.numel()}"
    )
    start = int(positions[0].item())
    length = 576  # (336/14)**2 CLIP-L-336 patch tokens
    return start, length

def _validate_dataset_example(tokenizer, image_processor):
    """Load one training example through their real dataset class and check it."""
    from llava import conversation as conversation_lib
    from llava.conversation import conv_templates
    from llava.train.train import DataArguments, LazySupervisedDataset

    # Training uses --version v1; mirror that for preprocess().
    conversation_lib.default_conversation = conv_templates["v1"]

    data_args = DataArguments(
        data_path=TRAIN_JSON,
        segment_path=SEGMENTS_NPZ,
        is_multimodal=True,
        image_folder=IMGS_DIR,
        image_aspect_ratio="pad",
        use_bbox=True,
        use_mask=True,
    )
    multimodal_cfg = dict(
        is_multimodal=True,
        image_folder=IMGS_DIR,
        use_bbox=True,
        use_mask=True,
        image_aspect_ratio="pad",
        use_im_start_end=False,
        image_processor=image_processor,
    )
    dataset = LazySupervisedDataset(
        data_path=TRAIN_JSON,
        segment_path=SEGMENTS_NPZ,
        tokenizer=tokenizer,
        data_args=data_args,
        multimodal_cfg=multimodal_cfg,
    )
    example = dataset[0]
    assert "bboxes" in example, "dataset produced no 'bboxes' entry"
    weak = example["bboxes"][0]["weak"]
    assert weak, "'weak' mask list is empty"
    for mask in weak:
        assert tuple(mask.shape) == (24, 24), f"expected 24x24 mask, got {tuple(mask.shape)}"
    print(f"Validated one LazySupervisedDataset example: {len(weak)} weak mask(s) at 24x24")

if __name__ == "__main__":
    _run_extraction(sys.argv[1:])

__all__ = [
    "_parse_extract_args",
    "_file_sha1",
    "_load_a3tune_model",
    "_write_load_report",
    "_build_a3tune_prompt",
    "_grounding_from_attentions",
    "_run_extraction",
    "_image_token_span",
    "_validate_dataset_example",
]
