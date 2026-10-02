"""Contrast scaling around the channel mean."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from radaug import _random as rnd
from radaug.base import IntensityAugmentation, check_range


@dataclass(frozen=True, kw_only=True)
class Contrast(IntensityAugmentation):
    """Scale deviations from the per-channel mean: ``(x - mean) * factor + mean`` (in place).

    The original value range is not preserved.

    Attributes:
        prob: Probability of applying the augmentation.
        contrast_range: ``(min, max)`` range of the contrast factor.
        synchronize_channels: Use one factor for all channels.
    """

    prob: float = 0.15
    contrast_range: tuple[float, float] = (0.75, 1.25)
    synchronize_channels: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        check_range("contrast_range", self.contrast_range)

    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        count = 1 if self.synchronize_channels else image.shape[0]
        factors = [rnd.uniform(*self.contrast_range) for _ in range(count)]
        tensor = torch.tensor(factors, dtype=image.dtype, device=image.device).view(-1, 1, 1, 1)
        mean = image.mean(dim=(1, 2, 3), keepdim=True)
        # (x - mean) * f + mean == x * f + mean * (1 - f): two passes over the image
        return image.mul_(tensor).add_(mean * (1 - tensor))
