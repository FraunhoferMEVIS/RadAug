"""Gamma correction."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from radaug import _random as rnd
from radaug.base import IntensityAugmentation, check_probability, check_range

_EPS = 1e-7


@dataclass(frozen=True, kw_only=True)
class Gamma(IntensityAugmentation):
    """Per channel ``((x - min) / (max - min)) ** gamma * (max - min) + min`` (in place).

    Optionally inverts the channel around the transform and rescales it to its original mean and
    standard deviation.

    Attributes:
        prob: Probability of applying the augmentation.
        gamma_range: ``(min, max)`` range (> 0) of the gamma exponent.
        p_invert: Per channel probability of applying the gamma to the negated image.
        p_retain_stats: Per channel probability of restoring the original mean and std afterwards.
        synchronize_channels: Use one gamma for all channels.
    """

    prob: float = 0.3
    gamma_range: tuple[float, float] = (0.7, 1.5)
    p_invert: float = 0.1
    p_retain_stats: float = 1.0
    synchronize_channels: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        check_probability("p_invert", self.p_invert)
        check_probability("p_retain_stats", self.p_retain_stats)
        check_range("gamma_range", self.gamma_range, strictly_above=0.0)

    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        shared = rnd.uniform(*self.gamma_range) if self.synchronize_channels else None
        for c in range(image.shape[0]):
            invert = rnd.chance(self.p_invert)
            retain = rnd.chance(self.p_retain_stats)
            gamma = shared if shared is not None else rnd.uniform(*self.gamma_range)
            _gamma_(image[c], gamma, invert, retain)
        return image


def _gamma_(x: torch.Tensor, gamma: float, invert: bool, retain_stats: bool) -> None:
    """Apply the gamma correction to the channel ``x`` in place."""
    if invert:
        x.neg_()
    if retain_stats:
        mean, std = x.mean(), x.std()
    low, high = torch.aminmax(x)
    span = high - low
    x.sub_(low).div_(span.clamp(min=_EPS)).pow_(gamma).mul_(span).add_(low)
    if retain_stats:
        x.sub_(x.mean()).mul_(std / x.std().clamp(min=_EPS)).add_(mean)
    if invert:
        x.neg_()
