"""Dropping of an entire input channel (e.g. one MRI sequence)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from radaug.base import IntensityAugmentation, check_probability


@dataclass(frozen=True)
class ChannelDropoutConfig:
    """Configuration of :class:`ChannelDropout`.

    Attributes:
        probabilities: Per channel probability of being dropped. Must be empty (disabled) or have
            one entry per image channel.
        fill_value: Replacement value of a dropped channel.
        use_mean: Replace the dropped channel by its own mean instead of ``fill_value``.
    """

    probabilities: tuple[float, ...] = ()
    fill_value: float = 0.0
    use_mean: bool = False

    def __post_init__(self) -> None:
        for p in self.probabilities:
            check_probability("probabilities", p)


class ChannelDropout(IntensityAugmentation):
    """Replace at most one channel by a constant.

    Each channel is sampled with its probability; if several trigger, one is picked with
    probability proportional to its drop probability.
    """

    def __init__(self, config: ChannelDropoutConfig | None = None) -> None:
        self.config = config or ChannelDropoutConfig()
        super().__init__(1.0)  # the per channel probabilities are the only gate

    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        if not cfg.probabilities:
            return image
        if len(cfg.probabilities) != image.shape[0]:
            msg = f"got {len(cfg.probabilities)} probabilities for {image.shape[0]} channels"
            raise ValueError(msg)
        probs = torch.tensor(cfg.probabilities, dtype=torch.float32)
        triggered = torch.nonzero(torch.bernoulli(probs)).flatten()
        if triggered.numel() == 0:
            return image
        weights = probs[triggered]
        chosen = int(triggered[torch.multinomial(weights / weights.sum(), 1)].item())
        image[chosen] = image[chosen].mean() if cfg.use_mean else cfg.fill_value
        return image
