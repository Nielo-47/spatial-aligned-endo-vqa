import torch
import torch.nn.functional as F
from core.attention import extract_training_heatmap

EPSILON = 1e-8
# Below this fraction of mask pixels covered, the grounding term (L_align) is
# numerically undefined (heat_inside / total_mask explodes toward 1/eps). Such
# samples contribute only the QA loss.
MASK_FLOOR = 1e-3


def attention_loss(heatmap_norm, mask_tensor, recall_weight=0.5):
    heat_inside = torch.sum(heatmap_norm * mask_tensor)

    # Precision: how much of the heat is inside the mask
    total_heat = torch.sum(heatmap_norm)
    precision_loss = 1.0 - heat_inside / (total_heat + EPSILON)

    # Recall: how much of the mask is covered by heat
    total_mask = torch.sum(mask_tensor)
    recall_loss = 1.0 - heat_inside / (total_mask + EPSILON)

    return precision_loss, recall_weight * recall_loss


def loss_fn(outputs, inputs, processor, mask_target, seg_weight, recall_weight=0.5, top_r=None, diag=None):
    # 1. Text Generation Loss (L_LLM)
    qa_loss = outputs.loss

    # 2. Visual Attention Alignment Loss (L_align)
    zero = torch.tensor(0.0, device=qa_loss.device)
    mask_tensor = mask_target.to("cuda")
    heatmap_2d = extract_training_heatmap(outputs, inputs, processor, top_r=top_r, verbose=False)

    if not (torch.isfinite(heatmap_2d).all() and torch.isfinite(mask_tensor).all()):
        if diag is not None:
            diag(
                "nonfinite_input",
                {
                    "heatmap_finite": bool(torch.isfinite(heatmap_2d).all()),
                    "mask_finite": bool(torch.isfinite(mask_tensor).all()),
                    "heatmap_min": float(heatmap_2d.min()),
                    "heatmap_max": float(heatmap_2d.max()),
                    "action": "grounding_skipped",
                },
            )
        return qa_loss, zero, zero, zero

    mask_small = F.interpolate(
        mask_tensor.unsqueeze(0).float(),
        size=heatmap_2d.shape,
        mode="bilinear",
        align_corners=False,
    ).squeeze()

    total_mask = mask_small.sum()
    if total_mask <= MASK_FLOOR:
        if diag is not None:
            heat_inside = torch.sum(heatmap_2d * mask_small)
            diag(
                "mask_degen",
                {
                    "total_mask": float(total_mask),
                    "heat_inside": float(heat_inside),
                    "recall_term_before_guard": float(1.0 - heat_inside / (total_mask + EPSILON)),
                    "action": "grounding_skipped",
                },
            )
        return qa_loss, zero, zero, zero

    # Unpack precision and recall losses
    precision_loss, recall_loss_alpha = attention_loss(heatmap_2d, mask_small, recall_weight)
    visual_loss = (precision_loss + recall_loss_alpha) * seg_weight

    return qa_loss, visual_loss, precision_loss, recall_loss_alpha


def text_only_loss_fn(outputs, **kwargs):
    qa_loss = outputs.loss
    zero = torch.tensor(0.0, device=qa_loss.device)
    return qa_loss, zero, zero, zero
