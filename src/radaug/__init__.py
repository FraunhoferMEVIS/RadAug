"""radaug: data augmentations for 3D medical image segmentation and object detection.

Every augmentation is a class built from a frozen config dataclass and exposes
``apply(image, boxes, labels, masks) -> Sample``. Intensity augmentations only change the image;
geometric ones also transform boxes, labels and instance masks. Everything runs on the device of
the input image.
"""

from __future__ import annotations

from radaug.base import Augmentation, Compose, IntensityAugmentation, Sample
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
from radaug.pipeline import PipelineConfig, build_pipeline

__all__ = [
    "GIN",
    "AdditiveBrightness",
    "AdditiveBrightnessConfig",
    "Augmentation",
    "ChannelDropout",
    "ChannelDropoutConfig",
    "Compose",
    "Contrast",
    "ContrastConfig",
    "Cutout",
    "CutoutConfig",
    "GINConfig",
    "Gamma",
    "GammaConfig",
    "GaussianBlur",
    "GaussianBlurConfig",
    "GaussianNoise",
    "GaussianNoiseConfig",
    "IntensityAugmentation",
    "LowResolution",
    "LowResolutionConfig",
    "MinBoxExtent",
    "MinBoxExtentConfig",
    "Mirror",
    "MirrorConfig",
    "MultiplicativeBrightness",
    "MultiplicativeBrightnessConfig",
    "PipelineConfig",
    "Rotation",
    "RotationConfig",
    "Sample",
    "Zoom",
    "ZoomConfig",
    "build_pipeline",
]
