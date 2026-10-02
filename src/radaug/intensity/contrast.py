"""Contrast scaling around the channel mean."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from radaug import _random as rnd
from radaug.base import IntensityAugmentation, check_probability, check_range


@dataclass(frozen=True)
class ContrastConfig:
    """Configuration of :class:`Contrast`.

    Attributes:
        prob: Probability of applying the augmentation.
        contrast_range: ``(min, max)`` range of the contrast factor.
        synchronize_channels: Use one factor for all channels.
    """

    prob: float = 0.15
    contrast_range: tuple[float, float] = (0.75, 1.25)
    synchronize_channels: bool = True

    def __post_init__(self) -> None:
        check_probability("prob", self.prob)
        check_range("contrast_range", self.contrast_range)


class Contrast(IntensityAugmentation):
    """Scale deviations from the per-channel mean: ``(x - mean) * factor + mean``.

    The original value range is not preserved.
    """

    def __init__(self, config: ContrastConfig | None = None) -> None:
        self.config = config or ContrastConfig()
        super().__init__(self.config.prob)

    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        count = 1 if cfg.synchronize_channels else image.shape[0]
        factors = [rnd.uniform(*cfg.contrast_range) for _ in range(count)]
        tensor = torch.tensor(factors, dtype=image.dtype, device=image.device).view(-1, 1, 1, 1)
        mean = image.mean(dim=(1, 2, 3), keepdim=True)
        return (image - mean) * tensor + mean
