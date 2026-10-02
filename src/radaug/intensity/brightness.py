"""Multiplicative and additive brightness changes."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from radaug import _random as rnd
from radaug.base import IntensityAugmentation, check_probability, check_range


@dataclass(frozen=True)
class MultiplicativeBrightnessConfig:
    """Configuration of :class:`MultiplicativeBrightness`.

    Attributes:
        prob: Probability of applying the augmentation.
        multiplier_range: ``(min, max)`` range of the multiplier.
        synchronize_channels: Use one multiplier for all channels.
    """

    prob: float = 0.2
    multiplier_range: tuple[float, float] = (0.75, 1.25)
    synchronize_channels: bool = True

    def __post_init__(self) -> None:
        check_probability("prob", self.prob)
        check_range("multiplier_range", self.multiplier_range)


class MultiplicativeBrightness(IntensityAugmentation):
    """Multiply the image by a random factor."""

    def __init__(self, config: MultiplicativeBrightnessConfig | None = None) -> None:
        self.config = config or MultiplicativeBrightnessConfig()
        super().__init__(self.config.prob)

    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        count = 1 if cfg.synchronize_channels else image.shape[0]
        factors = [rnd.uniform(*cfg.multiplier_range) for _ in range(count)]
        tensor = torch.tensor(factors, dtype=image.dtype, device=image.device)
        return image * tensor.view(-1, 1, 1, 1)


@dataclass(frozen=True)
class AdditiveBrightnessConfig:
    """Configuration of :class:`AdditiveBrightness`.

    Attributes:
        prob: Probability of applying the augmentation.
        mu: Mean of the Gaussian from which the additive shift is drawn.
        sigma: Standard deviation of that Gaussian (>= 0).
        synchronize_channels: Use one shift for all channels.
    """

    prob: float = 0.15
    mu: float = 0.0
    sigma: float = 0.3
    synchronize_channels: bool = True

    def __post_init__(self) -> None:
        check_probability("prob", self.prob)
        if self.sigma < 0:
            msg = f"sigma must be >= 0, got {self.sigma}"
            raise ValueError(msg)


class AdditiveBrightness(IntensityAugmentation):
    """Add a constant drawn from ``N(mu, sigma**2)`` to the image."""

    def __init__(self, config: AdditiveBrightnessConfig | None = None) -> None:
        self.config = config or AdditiveBrightnessConfig()
        super().__init__(self.config.prob)

    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        count = 1 if cfg.synchronize_channels else image.shape[0]
        shifts = [rnd.normal(cfg.mu, cfg.sigma) for _ in range(count)]
        tensor = torch.tensor(shifts, dtype=image.dtype, device=image.device)
        return image + tensor.view(-1, 1, 1, 1)
