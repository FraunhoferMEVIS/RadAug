"""Dropping of an entire input channel (e.g. one MRI sequence)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from radaug.base import Augmentation, Sample, check_image, check_probability


@dataclass(frozen=True, kw_only=True)
class ChannelDropout(Augmentation):
    """Replace at most one channel by a constant.

    Each channel is sampled with its probability; if several trigger, one is picked with
    probability proportional to its drop probability. The per channel probabilities are the only
    gate, there is no separate ``prob``.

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

    def apply(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ) -> Sample:
        """Drop at most one channel; ``boxes``, ``labels`` and ``masks`` are passed through."""
        check_image(image)
        if not self.probabilities:
            return Sample(image, boxes, labels, masks)
        if len(self.probabilities) != image.shape[0]:
            msg = f"got {len(self.probabilities)} probabilities for {image.shape[0]} channels"
            raise ValueError(msg)
        probs = torch.tensor(self.probabilities, dtype=torch.float32)
        triggered = torch.nonzero(torch.bernoulli(probs)).flatten()
        if triggered.numel() == 0:
            return Sample(image, boxes, labels, masks)
        weights = probs[triggered]
        chosen = int(triggered[torch.multinomial(weights / weights.sum(), 1)].item())
        out = image.clone()
        out[chosen] = out[chosen].mean() if self.use_mean else self.fill_value
        return Sample(out, boxes, labels, masks)
