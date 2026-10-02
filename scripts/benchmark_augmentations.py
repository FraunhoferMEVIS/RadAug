"""Benchmark the execution time of every radaug augmentation on CPU and GPU.

Each augmentation (probability 1, default parameters) and two pipelines are applied to a random
multi-channel volume with boxes, labels and instance masks. Input data is created beforehand, so
host-to-device transfer is not part of the timings. radaug augmentations work in place, so every
timed run gets a fresh copy of the data that is made outside the timed region (as for
batchgeneratorsv2).

Cases: the individual augmentations, ``pipeline_all_steps`` (every step) and ``pipeline_common``
(without GIN, channel dropout and min-box-extent, i.e. only the steps that also exist in
``batchgeneratorsv2``; see ``benchmark_batchgeneratorsv2.py``).

One CSV per device is written to ``--out`` (``benchmark_cpu.csv``, ``benchmark_gpu.csv``) together
with ``metadata_radaug.json``. See ``benchmark_common.py`` for the columns.

Usage:
    uv run scripts/benchmark_augmentations.py                         # 128/256/384, CPU and GPU
    uv run scripts/benchmark_augmentations.py --sizes 128 256 --repeats 5
    uv run scripts/benchmark_augmentations.py --devices cuda --only zoom rotation gin
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
from typing import TYPE_CHECKING

import torch
from benchmark_common import (
    Runner,
    add_common_arguments,
    make_inputs,
    run_benchmark,
)

from radaug import (
    GIN,
    AdditiveBrightness,
    ChannelDropout,
    Contrast,
    Cutout,
    Gamma,
    GaussianBlur,
    GaussianNoise,
    LowResolution,
    MinBoxExtent,
    Mirror,
    MultiplicativeBrightness,
    Pipeline,
    Rotation,
    Sample,
    Zoom,
)

if TYPE_CHECKING:
    from radaug import Augmentation


def build_augmentations(channels: int, per_channel: bool) -> dict[str, Augmentation]:
    """All augmentations at probability 1 (default parameters) plus two pipelines."""
    dropout = ChannelDropout(probabilities=(0.5,) * channels)
    augmentations: dict[str, Augmentation] = {
        "zoom": Zoom(prob=1.0),
        "rotation": Rotation(prob=1.0),
        "cutout": Cutout(prob=1.0),
        "mirror": Mirror(prob=1.0),
        "min_box_extent": MinBoxExtent(),
        "gaussian_noise": GaussianNoise(prob=1.0),
        "gaussian_blur": GaussianBlur(prob=1.0),
        "multiplicative_brightness": MultiplicativeBrightness(prob=1.0),
        "additive_brightness": AdditiveBrightness(prob=1.0),
        "contrast": Contrast(prob=1.0),
        "low_resolution": LowResolution(prob=1.0),
        "gamma": Gamma(prob=1.0),
        "gin": GIN(prob=1.0),
        "channel_dropout": dropout,
    }
    if per_channel:
        augmentations |= {
            "gaussian_noise_per_channel": GaussianNoise(prob=1.0, synchronize_channels=False),
            "gaussian_blur_per_channel": GaussianBlur(prob=1.0, synchronize_channels=False),
            "multiplicative_brightness_per_channel": MultiplicativeBrightness(
                prob=1.0, synchronize_channels=False
            ),
            "additive_brightness_per_channel": AdditiveBrightness(
                prob=1.0, synchronize_channels=False
            ),
            "contrast_per_channel": Contrast(prob=1.0, synchronize_channels=False),
            "low_resolution_per_channel": LowResolution(prob=1.0, synchronize_channels=False),
            "gamma_per_channel": Gamma(prob=1.0, synchronize_channels=False),
            "gin_per_channel": GIN(prob=1.0, synchronize_channels=False),
        }
    steps = {
        "zoom": Zoom(prob=1.0),
        "rotation": Rotation(prob=1.0),
        "cutout": Cutout(prob=1.0),
        "mirror": Mirror(prob=1.0),
        "noise": GaussianNoise(prob=1.0),
        "blur": GaussianBlur(prob=1.0),
        "multiplicative_brightness": MultiplicativeBrightness(prob=1.0),
        "additive_brightness": AdditiveBrightness(prob=1.0),
        "contrast": Contrast(prob=1.0),
        "low_resolution": LowResolution(prob=1.0),
        "gamma": Gamma(prob=1.0),
    }
    augmentations["pipeline_all_steps"] = Pipeline(
        **steps, gin=GIN(prob=1.0), channel_dropout=dropout
    )
    augmentations["pipeline_common"] = Pipeline(
        **steps, min_box_extent=None, gin=None, channel_dropout=None
    )
    return augmentations


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_common_arguments(parser)
    parser.add_argument("--devices", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"])
    args = parser.parse_args()

    devices = [torch.device(d) for d in args.devices]
    if any(d.type == "cuda" for d in devices) and not torch.cuda.is_available():
        print("CUDA is not available, skipping the GPU benchmark")
        devices = [d for d in devices if d.type != "cuda"]
    if not devices:
        parser.error("no usable device")

    def make_data(size: int, device: torch.device) -> Sample:
        inputs = make_inputs(
            size, args.channels, args.instances, args.seed, getattr(torch, args.dtype)
        )
        return Sample(*(tensor.to(device) for tensor in inputs))

    def make_runners(sample: Sample) -> dict[str, Runner]:
        return {
            name: Runner(run=lambda state, aug=aug: aug.apply(*state), setup=sample.clone)
            for name, aug in build_augmentations(args.channels, args.per_channel).items()
        }

    run_benchmark(
        args,
        library="radaug",
        library_version=version("radaug"),
        devices=devices,
        csv_name=lambda d: f"benchmark_{'gpu' if d.type == 'cuda' else 'cpu'}.csv",
        make_data=make_data,
        make_runners=make_runners,
    )


if __name__ == "__main__":
    main()
