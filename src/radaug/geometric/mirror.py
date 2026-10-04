"""Random flipping along the spatial axes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from radaug import _random as rnd
from radaug.base import Augmentation, Sample, check_probability, check_targets

Axis = Literal["x", "y", "z"]

# axis name -> (dim in a (C, D, H, W) image and (N, D, H, W) masks, box columns of its min/max)
_AXES: dict[Axis, tuple[int, int]] = {"x": (3, 0), "y": (2, 1), "z": (1, 2)}


@dataclass(frozen=True, kw_only=True)
class Mirror(Augmentation):
    """Flip image, masks and boxes along a random subset of the enabled axes.

    The flipped image and masks are new tensors (a flip cannot be done in place); the boxes are
    updated in place.

    Attributes:
        prob: Probability of mirroring at all.
        axes: Axes (``"x"``, ``"y"``, ``"z"``) that may be flipped.
        axis_prob: Probability of flipping each enabled axis once mirroring fires.
    """

    prob: float = 0.5
    axes: tuple[Axis, ...] = ("x", "y", "z")
    axis_prob: float = 0.5

    def __post_init__(self) -> None:
        check_probability("prob", self.prob)
        check_probability("axis_prob", self.axis_prob)
        unknown = set(self.axes) - set(_AXES)
        if unknown:
            msg = f"axes must be a subset of 'x', 'y', 'z', got unknown {sorted(unknown)}"
            raise ValueError(msg)

    def apply(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ) -> Sample:
        """Flip the sample; see :class:`Mirror`."""
        check_targets(image, boxes, labels, masks)
        if not rnd.chance(self.prob):
            return Sample(image, boxes, labels, masks)

        flipped = [axis for axis in self.axes if rnd.chance(self.axis_prob)]
        if not flipped:
            return Sample(image, boxes, labels, masks)

        dims = [_AXES[axis][0] for axis in flipped]
        out_image = torch.flip(image, dims)
        out_masks = torch.flip(masks, dims) if masks is not None else None
        if boxes is not None:  # (tiny) boxes are updated in place
            for axis in flipped:
                dim, col = _AXES[axis]
                length = image.shape[dim]
                low, high = length - boxes[:, col + 3], length - boxes[:, col]
                boxes[:, col] = low
                boxes[:, col + 3] = high
        return Sample(out_image, boxes, labels, out_masks)
