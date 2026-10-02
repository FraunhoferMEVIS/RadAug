"""Gamma correction."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from radaug import _random as rnd
from radaug.base import IntensityAugmentation, check_probability, check_range

_EPS = 1e-7


@dataclass(frozen=True)
class GammaConfig:
    """Configuration of :class:`Gamma`.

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
        check_probability("prob", self.prob)
        check_probability("p_invert", self.p_invert)
        check_probability("p_retain_stats", self.p_retain_stats)
        check_range("gamma_range", self.gamma_range, strictly_above=0.0)


class Gamma(IntensityAugmentation):
    """Per channel ``((x - min) / (max - min)) ** gamma * (max - min) + min``.

    Optionally inverts the channel around the transform and rescales it to its original mean and
    standard deviation.
    """

    def __init__(self, config: GammaConfig | None = None) -> None:
        self.config = config or GammaConfig()
        super().__init__(self.config.prob)

    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        shared = rnd.uniform(*cfg.gamma_range) if cfg.synchronize_channels else None
        for c in range(image.shape[0]):
            invert = rnd.chance(cfg.p_invert)
            retain = rnd.chance(cfg.p_retain_stats)
            gamma = shared if shared is not None else rnd.uniform(*cfg.gamma_range)
            image[c] = _gamma(image[c], gamma, invert, retain)
        return image


def _gamma(x: torch.Tensor, gamma: float, invert: bool, retain_stats: bool) -> torch.Tensor:
    if invert:
        x = -x
    if retain_stats:
        mean, std = x.mean(), x.std()
    low, high = torch.aminmax(x)
    span = high - low
    x = ((x - low) / span.clamp(min=_EPS)) ** gamma * span + low
    if retain_stats:
        x = (x - x.mean()) * (std / x.std().clamp(min=_EPS)) + mean
    return -x if invert else x
