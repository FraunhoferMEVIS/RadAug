"""The full augmentation pipeline with RadYOLO's order and default parameters."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, TypeVar

from radaug.base import Augmentation, Compose
from radaug.geometric import (
    Cutout,
    CutoutConfig,
    MinBoxExtent,
    MinBoxExtentConfig,
    Mirror,
    MirrorConfig,
    Rotation,
    RotationConfig,
    Zoom,
    ZoomConfig,
)
from radaug.intensity import (
    GIN,
    AdditiveBrightness,
    AdditiveBrightnessConfig,
    ChannelDropout,
    ChannelDropoutConfig,
    Contrast,
    ContrastConfig,
    Gamma,
    GammaConfig,
    GaussianBlur,
    GaussianBlurConfig,
    GaussianNoise,
    GaussianNoiseConfig,
    GINConfig,
    LowResolution,
    LowResolutionConfig,
    MultiplicativeBrightness,
    MultiplicativeBrightnessConfig,
)

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    _C = TypeVar("_C", bound=DataclassInstance)
else:
    _C = TypeVar("_C")


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration of :func:`build_pipeline`; set a field to ``None`` to drop that step.

    The defaults are the ones of RadYOLO's ``config.yaml``. Note that GIN is disabled
    (``prob=0``) and channel dropout is a no-op (no probabilities) by default.

    Attributes:
        synchronize_channels: If not ``None``, overrides ``synchronize_channels`` of all intensity
            augmentations (RadYOLO: ``not do_intensity_augmentations_per_channel``).
    """

    zoom: ZoomConfig | None = field(default_factory=ZoomConfig)
    rotation: RotationConfig | None = field(default_factory=RotationConfig)
    cutout: CutoutConfig | None = field(default_factory=CutoutConfig)
    min_box_extent: MinBoxExtentConfig | None = field(default_factory=MinBoxExtentConfig)
    mirror: MirrorConfig | None = field(default_factory=MirrorConfig)
    noise: GaussianNoiseConfig | None = field(default_factory=GaussianNoiseConfig)
    blur: GaussianBlurConfig | None = field(default_factory=GaussianBlurConfig)
    multiplicative_brightness: MultiplicativeBrightnessConfig | None = field(
        default_factory=MultiplicativeBrightnessConfig
    )
    additive_brightness: AdditiveBrightnessConfig | None = field(
        default_factory=AdditiveBrightnessConfig
    )
    contrast: ContrastConfig | None = field(default_factory=ContrastConfig)
    low_resolution: LowResolutionConfig | None = field(default_factory=LowResolutionConfig)
    gamma: GammaConfig | None = field(default_factory=GammaConfig)
    gin: GINConfig | None = field(default_factory=GINConfig)
    channel_dropout: ChannelDropoutConfig | None = field(default_factory=ChannelDropoutConfig)
    synchronize_channels: bool | None = None


def build_pipeline(config: PipelineConfig | None = None) -> Compose:
    """Build RadYOLO's pipeline.

    Order: zoom, rotation, cutout, min box extent, mirror (geometric); noise, blur, multiplicative
    brightness, additive brightness, contrast, low resolution, gamma, GIN, channel dropout
    (intensity).
    """
    cfg = config or PipelineConfig()
    sync = cfg.synchronize_channels

    def sync_override(c: _C) -> _C:
        return c if sync is None else replace(c, synchronize_channels=sync)

    steps: list[Augmentation | None] = [
        Zoom(cfg.zoom) if cfg.zoom else None,
        Rotation(cfg.rotation) if cfg.rotation else None,
        Cutout(cfg.cutout) if cfg.cutout else None,
        MinBoxExtent(cfg.min_box_extent) if cfg.min_box_extent else None,
        Mirror(cfg.mirror) if cfg.mirror else None,
        GaussianNoise(sync_override(cfg.noise)) if cfg.noise else None,
        GaussianBlur(sync_override(cfg.blur)) if cfg.blur else None,
        MultiplicativeBrightness(sync_override(cfg.multiplicative_brightness))
        if cfg.multiplicative_brightness
        else None,
        AdditiveBrightness(sync_override(cfg.additive_brightness))
        if cfg.additive_brightness
        else None,
        Contrast(sync_override(cfg.contrast)) if cfg.contrast else None,
        LowResolution(sync_override(cfg.low_resolution)) if cfg.low_resolution else None,
        Gamma(sync_override(cfg.gamma)) if cfg.gamma else None,
        GIN(cfg.gin) if cfg.gin else None,
        ChannelDropout(cfg.channel_dropout) if cfg.channel_dropout else None,
    ]
    return Compose([step for step in steps if step is not None])
