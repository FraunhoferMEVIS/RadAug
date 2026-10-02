"""Helpers for keeping boxes, labels and instance masks aligned."""

from __future__ import annotations

import torch

from radaug.base import Sample

# Instance masks that are resampled per call by the geometric augmentations. Resampling in chunks
# bounds the float temporaries (one volume per mask) without a call per mask.
MASK_CHUNK = 4


def filter_targets(
    keep: torch.Tensor,
    image: torch.Tensor,
    boxes: torch.Tensor,
    labels: torch.Tensor | None,
    masks: torch.Tensor | None,
) -> Sample:
    """Keep only the instances flagged in ``keep`` (bool ``(N,)``) in boxes, labels and masks."""
    if bool(keep.all()):
        return Sample(image, boxes, labels, masks)
    keep_masks = keep.to(masks.device) if masks is not None else keep
    return Sample(
        image,
        boxes[keep],
        labels[keep.to(labels.device)] if labels is not None else None,
        masks[keep_masks] if masks is not None else None,
    )


def intersection_over_box(boxes: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """Fraction of each box ``(N, 6)`` covered by ``region`` ``(6,)``: intersection / box volume."""
    low = torch.maximum(boxes[:, :3], region[:3])
    high = torch.minimum(boxes[:, 3:], region[3:])
    inter = (high - low).clamp(min=0).prod(dim=1)
    volume = (boxes[:, 3:] - boxes[:, :3]).clamp(min=0).prod(dim=1)
    return inter / (volume + 1e-7)
