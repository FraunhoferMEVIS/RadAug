"""Additive Gaussian noise."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from radaug import _random as rnd
from radaug.base import IntensityAugmentation, check_range


@dataclass(frozen=True, kw_only=True)
class GaussianNoise(IntensityAugmentation):
    """Add zero-mean Gaussian noise (in place), generated on the device of the image.

    Attributes:
        prob: Probability of applying the noise.
        sigma_range: ``(min, max)`` range of the noise standard deviation.
        synchronize_channels: Share sigma and the noise volume across channels.
    """

    prob: float = 0.2
    sigma_range: tuple[float, float] = (0.0, 0.1)
    synchronize_channels: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        check_range("sigma_range", self.sigma_range, min_value=0.0)

    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        # One reusable noise volume (a single channel) is the only temporary.
        noise = torch.empty(image.shape[1:], dtype=image.dtype, device=image.device)
        if self.synchronize_channels:
            image.add_(noise.normal_(), alpha=rnd.uniform(*self.sigma_range))
            return image
        for c in range(image.shape[0]):
            image[c].add_(noise.normal_(), alpha=rnd.uniform(*self.sigma_range))
        return image
