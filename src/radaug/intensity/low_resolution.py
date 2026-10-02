"""Simulation of low-resolution acquisition."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812

from radaug import _random as rnd
from radaug.base import IntensityAugmentation, check_range


@dataclass(frozen=True, kw_only=True)
class LowResolution(IntensityAugmentation):
    """Downsample each axis by a random factor (nearest) and upsample back (trilinear).

    The result is written back into the image channel by channel, which limits the temporary
    memory to one channel.

    Attributes:
        prob: Probability of applying the augmentation.
        scale_range: ``(min, max)`` range (within (0, 1]) of the per-axis downsampling factor.
        synchronize_channels: Use the same three factors for all channels.
    """

    prob: float = 0.2
    scale_range: tuple[float, float] = (0.5, 1.0)
    synchronize_channels: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        check_range("scale_range", self.scale_range, strictly_above=0.0)
        if self.scale_range[1] > 1.0:
            msg = f"scale_range must be within (0, 1], got {self.scale_range}"
            raise ValueError(msg)

    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        original = tuple(image.shape[1:])

        def draw() -> tuple[int, ...]:
            scales = [rnd.uniform(*self.scale_range) for _ in range(3)]
            return tuple(max(1, round(n * s)) for n, s in zip(original, scales, strict=True))

        shared = draw() if self.synchronize_channels else None
        for c in range(image.shape[0]):
            image[c].copy_(_resample(image[c][None, None], shared or draw(), original)[0, 0])
        return image


def _resample(x: torch.Tensor, low: tuple[int, ...], original: tuple[int, ...]) -> torch.Tensor:
    """Nearest-downsample ``(B, C, D, H, W)`` to ``low``, then trilinearly back to ``original``."""
    down = F.interpolate(x, size=low, mode="nearest-exact")
    return F.interpolate(down, size=original, mode="trilinear", align_corners=False)
