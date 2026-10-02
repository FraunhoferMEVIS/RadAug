"""Benchmark the execution time of the batchgeneratorsv2 counterparts of the radaug augmentations.

The counterpart of ``benchmark_augmentations.py``: same volumes, case names, parameters, CSV
columns and timing procedure, but CPU only and using ``batchgeneratorsv2`` transforms. The results
of both scripts can be joined on ``volume_size`` and ``augmentation``.

Install the library in a separate dependency group and run:

    uv run --group compare scripts/benchmark_batchgeneratorsv2.py
    uv run --group compare scripts/benchmark_batchgeneratorsv2.py --sizes 128 256 --repeats 5

How the cases map to batchgeneratorsv2 (probability 1, radaug's default parameters):

* ``zoom`` / ``rotation``: ``SpatialTransform`` with only scaling (0.65-1.5, per axis) or only
  rotation (+-15 degrees about all axes). The output patch has the input's shape, and the image is
  resampled once with ``grid_sample``. radaug rescales and then crops/pads instead.
* ``cutout``: three ``BlankRectangleTransform`` (1 x 50%, 2 x 25%, 4 x 12.5% of the edge length,
  filled with a random value in the image's value range). batchgeneratorsv2 draws the rectangles
  independently for every channel.
* ``mirror``: ``MirrorTransform`` on all three axes.
* ``gaussian_noise``, ``gaussian_blur``, ``multiplicative_brightness``, ``additive_brightness``,
  ``contrast``, ``low_resolution``, ``gamma``: the equivalent intensity transforms
  (``--per-channel`` adds the variants with independent channels).
* ``pipeline_common``: all of the above in radaug's pipeline order, with the rotation and scaling
  combined in one ``SpatialTransform``.

Not available in batchgeneratorsv2 and therefore missing here: GIN, channel dropout, minimum box
extent and bounding boxes in general (``pipeline_all_steps``). Only a segmentation (one label map,
resampled with ``--seg-mode``, default nearest neighbour) is transformed alongside the image,
whereas radaug transforms ``--instances`` binary instance masks plus boxes.

batchgeneratorsv2 transforms modify their input in place, so every timed run gets a fresh copy of
the data that is created outside the timed region. The radaug benchmark does the same.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from importlib.metadata import version

import torch
from benchmark_common import Runner, add_common_arguments, make_inputs, run_benchmark

try:
    from batchgeneratorsv2.transforms.intensity.brightness import (
        BrightnessAdditiveTransform,
        MultiplicativeBrightnessTransform,
    )
    from batchgeneratorsv2.transforms.intensity.contrast import ContrastTransform
    from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
    from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
    from batchgeneratorsv2.transforms.noise.blank_rectangle import BlankRectangleTransform
    from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
    from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
    from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
    from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
    from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
except ImportError:
    sys.exit(
        "batchgeneratorsv2 is not installed; run this script with "
        "`uv run --group compare scripts/benchmark_batchgeneratorsv2.py`"
    )

ROTATION = math.radians(15.0)  # +- angle about every axis, as in radaug's Rotation
ZOOM_RANGE = (0.65, 1.5)  # as in radaug's Zoom
CUTOUT_PARAMS = ((0.5, 1), (0.25, 2), (0.125, 4))  # (edge fraction, repeats), as in radaug's Cutout


@dataclass(frozen=True)
class Data:
    """Image ``(C, D, H, W)`` and a label map ``(1, D, H, W)`` built from the instance masks."""

    image: torch.Tensor
    segmentation: torch.Tensor


def make_data(size: int, channels: int, instances: int, seed: int, dtype: str) -> Data:
    inputs = make_inputs(size, channels, instances, seed, getattr(torch, dtype))
    segmentation = torch.zeros(1, size, size, size, dtype=torch.int8)
    for i, mask in enumerate(inputs.masks):
        segmentation[0][mask.bool()] = i + 1
    return Data(inputs.image, segmentation)


def spatial(size: int, *, rotate: bool, zoom: bool, seg_mode: str) -> SpatialTransform:
    """Rotation and/or per-axis scaling that keeps the volume shape."""
    return SpatialTransform(
        patch_size=(size, size, size),
        patch_center_dist_from_border=0,
        random_crop=False,
        p_rotation=1.0 if rotate else 0.0,
        rotation=(-ROTATION, ROTATION),
        p_scaling=1.0 if zoom else 0.0,
        scaling=ZOOM_RANGE,
        p_synchronize_scaling_across_axes=0.0,
        mode_seg=seg_mode,
    )


def cutouts(size: int, value_range: tuple[float, float]) -> list[BlankRectangleTransform]:
    """Rectangles with edges of ``1 .. fraction * size`` voxels, filled with a random value."""
    return [
        BlankRectangleTransform(
            rectangle_size=((1, max(2, int(size * fraction) + 1)),) * 3,
            rectangle_value=value_range,
            num_rectangles=repeats,
        )
        for fraction, repeats in CUTOUT_PARAMS
    ]


def intensity(sync: bool) -> dict[str, object]:
    """The intensity transforms with radaug's default parameters."""
    return {
        "gaussian_noise": GaussianNoiseTransform(
            noise_variance=(0.0, 0.1), p_per_channel=1.0, synchronize_channels=sync
        ),
        "gaussian_blur": GaussianBlurTransform(
            blur_sigma=(0.5, 1.0),
            synchronize_channels=sync,
            synchronize_axes=False,
            p_per_channel=1.0,
        ),
        "multiplicative_brightness": MultiplicativeBrightnessTransform(
            multiplier_range=(0.75, 1.25), synchronize_channels=sync, p_per_channel=1.0
        ),
        "additive_brightness": BrightnessAdditiveTransform(
            mu=0.0, sigma=0.3, synchronize_channels=sync, p_per_channel=1.0
        ),
        "contrast": ContrastTransform(
            contrast_range=(0.75, 1.25),
            preserve_range=False,
            synchronize_channels=sync,
            p_per_channel=1.0,
        ),
        "low_resolution": SimulateLowResolutionTransform(
            scale=(0.5, 1.0),
            synchronize_channels=sync,
            synchronize_axes=False,
            ignore_axes=(),
            p_per_channel=1.0,
        ),
        "gamma": GammaTransform(
            gamma=(0.7, 1.5),
            p_invert_image=0.1,
            synchronize_channels=sync,
            p_per_channel=1.0,
            p_retain_stats=1.0,
        ),
    }


def build_transforms(data: Data, per_channel: bool, seg_mode: str) -> dict[str, object]:
    """The batchgeneratorsv2 counterparts of radaug's benchmark cases."""
    size = data.image.shape[-1]
    value_range = (float(data.image.min()), float(data.image.max()))
    mirror = MirrorTransform(allowed_axes=(0, 1, 2))
    transforms: dict[str, object] = {
        "zoom": spatial(size, rotate=False, zoom=True, seg_mode=seg_mode),
        "rotation": spatial(size, rotate=True, zoom=False, seg_mode=seg_mode),
        "cutout": ComposeTransforms(cutouts(size, value_range)),
        "mirror": mirror,
        **intensity(sync=True),
    }
    if per_channel:
        transforms |= {f"{k}_per_channel": v for k, v in intensity(sync=False).items()}
    transforms["pipeline_common"] = ComposeTransforms(
        [
            spatial(size, rotate=True, zoom=True, seg_mode=seg_mode),
            *cutouts(size, value_range),
            mirror,
            *intensity(sync=True).values(),
        ]
    )
    return transforms


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_common_arguments(parser)
    parser.add_argument(
        "--seg-mode",
        choices=["nearest", "bilinear"],
        default="nearest",
        help="resampling of the segmentation in SpatialTransform",
    )
    args = parser.parse_args()

    def run_case(state: dict[str, torch.Tensor], transform: object) -> object:
        return transform(**state)  # type: ignore[operator]

    def make_runners(data: Data) -> dict[str, Runner]:
        def fresh() -> dict[str, torch.Tensor]:  # in-place transforms need unmodified inputs
            return {"image": data.image.clone(), "segmentation": data.segmentation.clone()}

        return {
            name: Runner(run=lambda state, t=transform: run_case(state, t), setup=fresh)
            for name, transform in build_transforms(data, args.per_channel, args.seg_mode).items()
        }

    run_benchmark(
        args,
        library="batchgeneratorsv2",
        library_version=version("batchgeneratorsv2"),
        devices=[torch.device("cpu")],
        csv_name=lambda _device: "benchmark_batchgeneratorsv2_cpu.csv",
        make_data=lambda size, _device: make_data(
            size, args.channels, args.instances, args.seed, args.dtype
        ),
        make_runners=make_runners,
    )


if __name__ == "__main__":
    main()
