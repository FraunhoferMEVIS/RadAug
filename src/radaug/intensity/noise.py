"""Additive Gaussian noise."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from radaug import _random as rnd
from radaug.base import IntensityAugmentation, check_range


@dataclass(frozen=True, kw_only=True)
class GaussianNoise(IntensityAugmentation):
    """Add zero-mean Gaussian noise generated on the device of the image.

    Attributes:
        prob: Probability of applying the noise.
        sigma_range: ``(min, max)`` range of the noise standard deviation (RadYOLO calls it
            ``variance``, but it is used as a standard deviation).
        synchronize_channels: Share sigma and the noise volume across channels.
    """

    prob: float = 0.2
    sigma_range: tuple[float, float] = (0.0, 0.1)
    synchronize_channels: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        check_range("sigma_range", self.sigma_range, min_value=0.0)

    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        C = image.shape[0]
        if self.synchronize_channels:
            sigma = rnd.uniform(*self.sigma_range)
            noise = torch.randn(1, *image.shape[1:], dtype=image.dtype, device=image.device)
            return image + noise * sigma
        sigmas = torch.tensor(
            [rnd.uniform(*self.sigma_range) for _ in range(C)],
            dtype=image.dtype,
            device=image.device,
        )
        return image + torch.randn_like(image) * sigmas.view(C, 1, 1, 1)
