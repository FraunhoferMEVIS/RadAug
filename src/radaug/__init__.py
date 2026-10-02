"""radaug: data augmentations for 3D medical image segmentation and object detection.

Every augmentation is a keyword-only dataclass (its fields are the parameters) and exposes
``apply(image, boxes, labels, masks) -> Sample``. Intensity augmentations only change the image;
geometric ones also transform boxes, labels and instance masks. Everything runs on the device of
the input image.
"""

from __future__ import annotations

from radaug.base import Augmentation, Compose, IntensityAugmentation, Sample
from radaug.geometric import (
    Cutout,
    MinBoxExtent,
    Mirror,
    Rotation,
    Zoom,
)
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
from radaug.pipeline import Pipeline

__all__ = [
    "GIN",
    "AdditiveBrightness",
    "Augmentation",
    "ChannelDropout",
    "Compose",
    "Contrast",
    "Cutout",
    "Gamma",
    "GaussianBlur",
    "GaussianNoise",
    "IntensityAugmentation",
    "LowResolution",
    "MinBoxExtent",
    "Mirror",
    "MultiplicativeBrightness",
    "Pipeline",
    "Rotation",
    "Sample",
    "Zoom",
]
