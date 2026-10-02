"""Additive Gaussian noise."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from radaug import _random as rnd
from radaug.base import IntensityAugmentation, check_probability, check_range


@dataclass(frozen=True)
class GaussianNoiseConfig:
    """Configuration of :class:`GaussianNoise`.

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
        check_probability("prob", self.prob)
        check_range("sigma_range", self.sigma_range, min_value=0.0)


class GaussianNoise(IntensityAugmentation):
    """Add zero-mean Gaussian noise generated on the device of the image."""

    def __init__(self, config: GaussianNoiseConfig | None = None) -> None:
        self.config = config or GaussianNoiseConfig()
        super().__init__(self.config.prob)

    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        C = image.shape[0]
        if cfg.synchronize_channels:
            sigma = rnd.uniform(*cfg.sigma_range)
            return (
                image
                + torch.randn(1, *image.shape[1:], dtype=image.dtype, device=image.device) * sigma
            )
        sigmas = torch.tensor(
            [rnd.uniform(*cfg.sigma_range) for _ in range(C)],
            dtype=image.dtype,
            device=image.device,
        )
        return image + torch.randn_like(image) * sigmas.view(C, 1, 1, 1)
