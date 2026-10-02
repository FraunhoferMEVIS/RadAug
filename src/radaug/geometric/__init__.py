"""Geometric augmentations (transform image, boxes, labels and masks together)."""

from __future__ import annotations

from radaug.geometric.box_extent import MinBoxExtent, MinBoxExtentConfig
from radaug.geometric.cutout import Cutout, CutoutConfig
from radaug.geometric.mirror import Mirror, MirrorConfig
from radaug.geometric.rotation import Rotation, RotationConfig
from radaug.geometric.zoom import Zoom, ZoomConfig

__all__ = [
    "Cutout",
    "CutoutConfig",
    "MinBoxExtent",
    "MinBoxExtentConfig",
    "Mirror",
    "MirrorConfig",
    "Rotation",
    "RotationConfig",
    "Zoom",
    "ZoomConfig",
]
