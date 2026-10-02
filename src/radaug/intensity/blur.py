"""Separable Gaussian blur."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812

from radaug import _random as rnd
from radaug.base import IntensityAugmentation, check_range


@dataclass(frozen=True, kw_only=True)
class GaussianBlur(IntensityAugmentation):
    """Blur with an anisotropic Gaussian (independent sigma per axis, zero padding at borders).

    The result is written back into the image channel by channel, so only about two channels of
    temporary memory are needed. The three 1D convolutions are done with ``conv1d`` on a reshaped
    volume, which is faster than ``conv3d`` in float32 and half precision.

    Attributes:
        prob: Probability of applying the blur.
        sigma_range: ``(min, max)`` range (voxels, > 0) from which a sigma is drawn per axis.
        synchronize_channels: Share the three sigmas across channels.
    """

    prob: float = 0.2
    sigma_range: tuple[float, float] = (0.5, 1.0)
    synchronize_channels: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        check_range("sigma_range", self.sigma_range, strictly_above=0.0)

    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        kernels = self._draw_kernels(image.device) if self.synchronize_channels else None
        for c in range(image.shape[0]):
            channel_kernels = kernels or self._draw_kernels(image.device)
            image[c].copy_(_blur_conv1d(image[c], channel_kernels))
        return image

    def _draw_kernels(self, device: torch.device) -> list[torch.Tensor]:
        """One float32 1D Gaussian kernel per axis (D, H, W) with randomly drawn sigmas."""
        return [_kernel(rnd.uniform(*self.sigma_range), device) for _ in range(3)]


def _kernel(sigma: float, device: torch.device) -> torch.Tensor:
    """Normalised float32 1D Gaussian with radius ``max(1, ceil(3 * sigma))``."""
    radius = max(1, math.ceil(3 * sigma))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    kernel = torch.exp(-(x**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def _blur_conv1d(x: torch.Tensor, kernels: list[torch.Tensor]) -> torch.Tensor:
    """Blur one channel ``(D, H, W)``: ``conv1d`` along each axis (moved last), zero padding."""
    for axis, kernel in enumerate(kernels):
        moved = x.movedim(axis, -1)
        shape = moved.shape
        weight = kernel.to(x.dtype).view(1, 1, -1)
        out = F.conv1d(moved.reshape(-1, 1, shape[-1]), weight, padding=(kernel.numel() - 1) // 2)
        x = out.view(shape).movedim(-1, axis)
    return x
