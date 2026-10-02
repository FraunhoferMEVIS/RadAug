"""Separable Gaussian blur."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812

from radaug import _random as rnd
from radaug.base import IntensityAugmentation, check_probability, check_range


@dataclass(frozen=True)
class GaussianBlurConfig:
    """Configuration of :class:`GaussianBlur`.

    Attributes:
        prob: Probability of applying the blur.
        sigma_range: ``(min, max)`` range (voxels, > 0) from which a sigma is drawn per axis.
        synchronize_channels: Share the three sigmas across channels.
    """

    prob: float = 0.2
    sigma_range: tuple[float, float] = (0.5, 1.0)
    synchronize_channels: bool = True

    def __post_init__(self) -> None:
        check_probability("prob", self.prob)
        check_range("sigma_range", self.sigma_range, strictly_above=0.0)


class GaussianBlur(IntensityAugmentation):
    """Blur with an anisotropic Gaussian (independent sigma per axis, zero padding at borders)."""

    def __init__(self, config: GaussianBlurConfig | None = None) -> None:
        self.config = config or GaussianBlurConfig()
        super().__init__(self.config.prob)

    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        if cfg.synchronize_channels:
            sigmas = [rnd.uniform(*cfg.sigma_range) for _ in range(3)]
            return _blur(image[:, None], sigmas)[:, 0]
        for c in range(image.shape[0]):
            sigmas = [rnd.uniform(*cfg.sigma_range) for _ in range(3)]
            image[c] = _blur(image[c][None, None], sigmas)[0, 0]
        return image


def _kernel(sigma: float, like: torch.Tensor) -> torch.Tensor:
    """Normalised 1D Gaussian with radius ``max(1, ceil(3 * sigma))``."""
    radius = max(1, math.ceil(3 * sigma))
    x = torch.arange(-radius, radius + 1, dtype=like.dtype, device=like.device)
    kernel = torch.exp(-(x**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def _blur(x: torch.Tensor, sigmas: list[float]) -> torch.Tensor:
    """Blur ``(B, 1, D, H, W)`` with per-axis (D, H, W) sigmas using three 1D convolutions."""
    for axis, sigma in enumerate(sigmas):
        kernel = _kernel(sigma, x)
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = kernel.numel()
        padding = [0, 0, 0]
        padding[axis] = (kernel.numel() - 1) // 2
        x = F.conv3d(x, kernel.view(shape), padding=tuple(padding))
    return x
