"""The full augmentation pipeline with RadYOLO's order and default parameters."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, TypeVar

from radaug.base import Augmentation, Sample
from radaug.geometric import Cutout, MinBoxExtent, Mirror, Rotation, Zoom
from radaug.intensity import (
    GIN,
    AdditiveBrightness,
    ChannelDropout,
    Contrast,
    Gamma,
    GaussianBlur,
    GaussianNoise,
    LowResolution,
    MultiplicativeBrightness,
)

if TYPE_CHECKING:
    import torch
    from _typeshed import DataclassInstance

    _A = TypeVar("_A", bound=DataclassInstance)
else:
    _A = TypeVar("_A")


@dataclass(frozen=True, kw_only=True)
class Pipeline(Augmentation):
    """RadYOLO's augmentation pipeline; pass ``None`` for a step to drop it.

    Each step defaults to the augmentation with RadYOLO's ``config.yaml`` parameters (note that GIN
    is disabled with ``prob=0`` and channel dropout is a no-op without probabilities), e.g.
    ``Pipeline(zoom=Zoom(prob=0.3), rotation=None, gin=GIN(prob=0.2))``.

    Order: zoom, rotation, cutout, min box extent, mirror (geometric); noise, blur, multiplicative
    brightness, additive brightness, contrast, low resolution, gamma, GIN, channel dropout
    (intensity).

    Attributes:
        synchronize_channels: If not ``None``, overrides ``synchronize_channels`` of all intensity
            steps that have it (RadYOLO: ``not do_intensity_augmentations_per_channel``).
    """

    zoom: Zoom | None = field(default_factory=Zoom)
    rotation: Rotation | None = field(default_factory=Rotation)
    cutout: Cutout | None = field(default_factory=Cutout)
    min_box_extent: MinBoxExtent | None = field(default_factory=MinBoxExtent)
    mirror: Mirror | None = field(default_factory=Mirror)
    noise: GaussianNoise | None = field(default_factory=GaussianNoise)
    blur: GaussianBlur | None = field(default_factory=GaussianBlur)
    multiplicative_brightness: MultiplicativeBrightness | None = field(
        default_factory=MultiplicativeBrightness
    )
    additive_brightness: AdditiveBrightness | None = field(default_factory=AdditiveBrightness)
    contrast: Contrast | None = field(default_factory=Contrast)
    low_resolution: LowResolution | None = field(default_factory=LowResolution)
    gamma: Gamma | None = field(default_factory=Gamma)
    gin: GIN | None = field(default_factory=GIN)
    channel_dropout: ChannelDropout | None = field(default_factory=ChannelDropout)
    synchronize_channels: bool | None = None

    @cached_property
    def steps(self) -> tuple[Augmentation, ...]:
        """The enabled augmentations in the order they are applied."""

        def sync(step: _A | None) -> _A | None:
            if step is None or self.synchronize_channels is None:
                return step
            return replace(step, synchronize_channels=self.synchronize_channels)

        ordered = (
            self.zoom,
            self.rotation,
            self.cutout,
            self.min_box_extent,
            self.mirror,
            sync(self.noise),
            sync(self.blur),
            sync(self.multiplicative_brightness),
            sync(self.additive_brightness),
            sync(self.contrast),
            sync(self.low_resolution),
            sync(self.gamma),
            self.gin,
            self.channel_dropout,
        )
        return tuple(step for step in ordered if step is not None)

    def apply(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ) -> Sample:
        """Run all enabled steps in order and return the final sample."""
        sample = Sample(image, boxes, labels, masks)
        for step in self.steps:
            sample = step.apply(*sample)
        return sample
