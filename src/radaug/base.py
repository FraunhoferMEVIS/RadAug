"""Core types: the :class:`Sample` container, augmentation base classes and :class:`Compose`.

Conventions used everywhere in the package:

* ``image``: floating point tensor ``(C, D, H, W)`` (D = z, H = y, W = x).
* ``boxes``: ``(N, 6)`` floating point tensor ``[x1, y1, z1, x2, y2, z2]`` in absolute voxel
  coordinates (min corner, max corner); ``x`` indexes ``W``, ``y`` indexes ``H`` and ``z``
  indexes ``D``.
* ``labels``: ``(N,)`` tensor of any dtype, aligned with ``boxes``.
* ``masks``: ``(N, D, H, W)`` per-instance masks, aligned with ``boxes``.

Augmentations work **in place** where possible to save memory and time: the tensors passed to
``apply`` may be modified and the returned tensors may share their storage. Always continue with
the returned :class:`Sample` and do not reuse the inputs afterwards; call :meth:`Sample.clone`
first if the originals are still needed. Augmentations that cannot work in place (``Zoom``,
``Mirror``) return new tensors; ``Rotation`` returns a new image but uses its input as scratch
space, so the input is no longer valid.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, NamedTuple

from radaug import _random as rnd

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


class Sample(NamedTuple):
    """An image together with its optional instance targets."""

    image: torch.Tensor
    boxes: torch.Tensor | None = None
    labels: torch.Tensor | None = None
    masks: torch.Tensor | None = None

    def clone(self) -> Sample:
        """Return a deep copy (use it to keep the original, as augmentations work in place)."""
        image, boxes, labels, masks = self
        return Sample(
            image.clone(),
            None if boxes is None else boxes.clone(),
            None if labels is None else labels.clone(),
            None if masks is None else masks.clone(),
        )


class Augmentation(ABC):
    """Base class of all augmentations.

    Augmentations modify their inputs in place where possible (see the module docstring), so use
    the returned sample and not the inputs. An augmentation that does not fire (probability
    gate) returns the input tensors unchanged.
    """

    @abstractmethod
    def apply(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ) -> Sample:
        """Augment a sample on the device of ``image``.

        Args:
            image: Image ``(C, D, H, W)``.
            boxes: Boxes ``(N, 6)``, only used by geometric augmentations.
            labels: Labels ``(N,)``, only used by geometric augmentations.
            masks: Instance masks ``(N, D, H, W)``, only used by geometric augmentations.

        Returns:
            The augmented sample. Intensity augmentations return the targets untouched.
        """

    def __call__(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ) -> Sample:
        """Alias for :meth:`apply`."""
        return self.apply(image, boxes, labels, masks)


class IntensityAugmentation(Augmentation):
    """Base class for augmentations that only change voxel values.

    Subclasses are keyword-only dataclasses with a ``prob`` field (the probability that the
    augmentation fires on a call) and implement :meth:`_transform`, which modifies the image in
    place.
    """

    prob: float

    def __post_init__(self) -> None:
        check_probability("prob", self.prob)

    @abstractmethod
    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        """Transform ``image`` in place and return it (or a new tensor if that is impossible)."""

    def apply(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ) -> Sample:
        """Augment ``image``; ``boxes``, ``labels`` and ``masks`` are passed through unchanged."""
        check_image(image)
        if not rnd.chance(self.prob):
            return Sample(image, boxes, labels, masks)
        return Sample(self._transform(image), boxes, labels, masks)


class Compose(Augmentation):
    """Apply a sequence of augmentations one after the other."""

    def __init__(self, transforms: Sequence[Augmentation]) -> None:
        self.transforms = tuple(transforms)

    def apply(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ) -> Sample:
        """Run all transforms in order and return the final sample."""
        sample = Sample(image, boxes, labels, masks)
        for transform in self.transforms:
            sample = transform.apply(*sample)
        return sample


# ----------------------------------------------------------------------------- validation


def check_image(image: torch.Tensor) -> None:
    """Raise if ``image`` is not a floating point ``(C, D, H, W)`` tensor."""
    if image.ndim != 4:
        msg = f"image must have shape (C, D, H, W), got {tuple(image.shape)}"
        raise ValueError(msg)
    if not image.is_floating_point():
        msg = f"image must be a floating point tensor, got {image.dtype}"
        raise TypeError(msg)


def check_targets(
    image: torch.Tensor,
    boxes: torch.Tensor | None,
    labels: torch.Tensor | None,
    masks: torch.Tensor | None,
) -> None:
    """Raise if the image and its (optional) targets have inconsistent shapes."""
    check_image(image)
    if boxes is not None:
        if boxes.ndim != 2 or boxes.shape[1] != 6:
            msg = f"boxes must have shape (N, 6), got {tuple(boxes.shape)}"
            raise ValueError(msg)
        if not boxes.is_floating_point():
            msg = f"boxes must be a floating point tensor, got {boxes.dtype}"
            raise TypeError(msg)
    if labels is not None:
        if boxes is None:
            msg = "labels were given without boxes"
            raise ValueError(msg)
        if labels.shape[:1] != boxes.shape[:1]:
            msg = f"labels {tuple(labels.shape)} must have one entry per box {tuple(boxes.shape)}"
            raise ValueError(msg)
    if masks is not None:
        if masks.ndim != 4 or masks.shape[1:] != image.shape[1:]:
            expected = (masks.shape[0], *image.shape[1:])
            msg = f"masks must have shape (N, D, H, W) = {expected}, got {tuple(masks.shape)}"
            raise ValueError(msg)
        if boxes is not None and masks.shape[0] != boxes.shape[0]:
            msg = f"masks {tuple(masks.shape)} must have one entry per box {tuple(boxes.shape)}"
            raise ValueError(msg)


def check_probability(name: str, value: float) -> None:
    """Raise unless ``0 <= value <= 1``."""
    if not 0.0 <= value <= 1.0:
        msg = f"{name} must be in [0, 1], got {value}"
        raise ValueError(msg)


def check_range(
    name: str,
    value: tuple[float, float],
    *,
    min_value: float | None = None,
    strictly_above: float | None = None,
) -> None:
    """Raise unless ``value = (low, high)`` is ordered and within the optional bounds."""
    low, high = value
    if low > high:
        msg = f"{name} must be (low, high) with low <= high, got {value}"
        raise ValueError(msg)
    if min_value is not None and low < min_value:
        msg = f"{name} must be >= {min_value}, got {value}"
        raise ValueError(msg)
    if strictly_above is not None and low <= strictly_above:
        msg = f"{name} must be > {strictly_above}, got {value}"
        raise ValueError(msg)
