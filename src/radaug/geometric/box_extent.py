"""Enforce a minimum box size."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from radaug.base import Augmentation, Sample, check_targets


@dataclass(frozen=True)
class MinBoxExtentConfig:
    """Configuration of :class:`MinBoxExtent`.

    Attributes:
        min_extent: Minimum box size in voxels along every axis.
    """

    min_extent: float = 1.0

    def __post_init__(self) -> None:
        if self.min_extent < 0:
            msg = f"min_extent must be >= 0, got {self.min_extent}"
            raise ValueError(msg)


class MinBoxExtent(Augmentation):
    """Grow boxes thinner than ``min_extent`` along an axis to that size, keeping their centre.

    Geometric augmentations can squash boxes to zero width; this is applied after them.
    The image and masks are returned unchanged.
    """

    def __init__(self, config: MinBoxExtentConfig | None = None) -> None:
        self.config = config or MinBoxExtentConfig()

    def apply(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ) -> Sample:
        """Grow thin boxes; see :class:`MinBoxExtent`."""
        check_targets(image, boxes, labels, masks)
        if boxes is None:
            return Sample(image, boxes, labels, masks)
        low, high = boxes[:, :3], boxes[:, 3:]
        center = (low + high) / 2
        half = torch.clamp((high - low) / 2, min=self.config.min_extent / 2)
        return Sample(image, torch.cat([center - half, center + half], dim=1), labels, masks)
