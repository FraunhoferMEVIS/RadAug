"""Intensity augmentations (change voxel values only; boxes, labels and masks are untouched)."""

from __future__ import annotations

from radaug.intensity.blur import GaussianBlur, GaussianBlurConfig
from radaug.intensity.brightness import (
    AdditiveBrightness,
    AdditiveBrightnessConfig,
    MultiplicativeBrightness,
    MultiplicativeBrightnessConfig,
)
from radaug.intensity.channel_dropout import ChannelDropout, ChannelDropoutConfig
from radaug.intensity.contrast import Contrast, ContrastConfig
from radaug.intensity.gamma import Gamma, GammaConfig
from radaug.intensity.gin import GIN, GINConfig
from radaug.intensity.low_resolution import LowResolution, LowResolutionConfig
from radaug.intensity.noise import GaussianNoise, GaussianNoiseConfig

__all__ = [
    "GIN",
    "AdditiveBrightness",
    "AdditiveBrightnessConfig",
    "ChannelDropout",
    "ChannelDropoutConfig",
    "Contrast",
    "ContrastConfig",
    "GINConfig",
    "Gamma",
    "GammaConfig",
    "GaussianBlur",
    "GaussianBlurConfig",
    "GaussianNoise",
    "GaussianNoiseConfig",
    "LowResolution",
    "LowResolutionConfig",
    "MultiplicativeBrightness",
    "MultiplicativeBrightnessConfig",
]
