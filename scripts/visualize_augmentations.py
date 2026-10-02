"""Render one sanity-check image per augmentation.

A synthetic two-channel phantom (ellipsoidal "body", a lattice, an L-shaped orientation marker and
two lesions with boxes and instance masks) is augmented several times. Every figure shows the
original and a number of random samples; each row has four axial slices, a coronal and a sagittal
slice (to see 3D effects) and the intensity histogram against the original. Boxes and mask
contours are overlaid on every slice they intersect.

Usage:
    uv run scripts/visualize_augmentations.py --out augmentation_samples
    uv run scripts/visualize_augmentations.py --only zoom rotation --samples 6 --device cuda
"""

from __future__ import annotations

import argparse
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import torch

from radaug import (
    GIN,
    AdditiveBrightness,
    Augmentation,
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
    from collections.abc import Callable

    import numpy as np
    from matplotlib.axes import Axes

AXIAL_FRACTIONS = (0.25, 0.4, 0.55, 0.7)  # fractions of D
CORONAL_FRACTION = 0.5  # fraction of H
SAGITTAL_FRACTION = 0.375  # fraction of W
LABEL_COLORS = {1: "tab:red", 2: "tab:cyan", 3: "tab:orange"}


# --------------------------------------------------------------------------------------- phantom


def make_phantom(device: torch.device) -> Sample:
    """Create a 2-channel ``(2, 48, 64, 64)`` phantom with two lesions (boxes, labels, masks)."""
    D, H, W = 48, 64, 64
    z, y, x = torch.meshgrid(
        torch.arange(D, dtype=torch.float32),
        torch.arange(H, dtype=torch.float32),
        torch.arange(W, dtype=torch.float32),
        indexing="ij",
    )

    def ellipsoid(
        center: tuple[float, float, float], radii: tuple[float, float, float]
    ) -> torch.Tensor:
        (cz, cy, cx), (rz, ry, rx) = center, radii
        return ((z - cz) / rz) ** 2 + ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2 <= 1

    body = ellipsoid((23.5, 31.5, 31.5), (19, 27, 27))
    inner = ellipsoid((23.5, 31.5, 31.5), (17, 25, 25))
    shell = body & ~inner
    lattice = ((z % 8 == 0) | (y % 8 == 0) | (x % 8 == 0)) & inner

    # L-shaped marker: makes flips and rotations unambiguous.
    marker = ((z >= 10) & (z < 14)) & (
        ((y >= 20) & (y < 38) & (x >= 20) & (x < 25))
        | ((y >= 20) & (y < 25) & (x >= 20) & (x < 37))
    )
    lesion_a = ellipsoid((22, 30, 24), (6, 6, 6))
    lesion_b = ellipsoid((26, 38, 42), (5, 8, 5))
    masks = torch.stack([lesion_a, lesion_b]).to(torch.uint8)

    gradient = 0.7 + 0.6 * x / W
    ch0 = 0.25 * body + 0.35 * shell + 0.1 * lattice
    ch0 = torch.where(marker, torch.tensor(0.9), ch0)
    ch0 = torch.where(lesion_a, torch.tensor(1.0), ch0)
    ch0 = torch.where(lesion_b, torch.tensor(0.75), ch0)
    ch1 = 0.5 * body * gradient + 0.2 * shell + 0.08 * lattice
    ch1 = torch.where(marker, torch.tensor(0.15), ch1)
    ch1 = torch.where(lesion_a, torch.tensor(0.15), ch1)
    ch1 = torch.where(lesion_b, torch.tensor(0.95), ch1)

    generator = torch.Generator().manual_seed(0)
    image = torch.stack([ch0, ch1]) + 0.02 * torch.randn(2, D, H, W, generator=generator)
    # z-score per channel: the default parameters (e.g. noise sigma, brightness shifts) assume
    # roughly unit-variance input.
    mean, std = image.mean(dim=(1, 2, 3), keepdim=True), image.std(dim=(1, 2, 3), keepdim=True)
    image = (image - mean) / std

    boxes = []
    for mask in masks:
        idx = torch.nonzero(mask)  # (K, 3) as (z, y, x)
        low, high = idx.min(dim=0).values, idx.max(dim=0).values + 1
        boxes.append([low[2], low[1], low[0], high[2], high[1], high[0]])
    return Sample(
        image.to(device),
        torch.tensor(boxes, dtype=torch.float32, device=device),
        torch.tensor([1, 2], device=device),
        masks.to(device),
    )


def add_flat_box(sample: Sample) -> Sample:
    """Append a box with zero extent along z (and an empty mask) to show ``MinBoxExtent``."""
    assert sample.boxes is not None
    assert sample.labels is not None
    assert sample.masks is not None
    flat = torch.tensor([[24.0, 18.0, 15.0, 36.0, 26.0, 15.0]], device=sample.boxes.device)
    return Sample(
        sample.image,
        torch.cat([sample.boxes, flat]),
        torch.cat([sample.labels, torch.tensor([3], device=sample.labels.device)]),
        torch.cat([sample.masks, torch.zeros_like(sample.masks[:1])]),
    )


# ---------------------------------------------------------------------------------------- specs


@dataclass(frozen=True)
class Spec:
    """One figure: the augmentation, the channels to show and an optional input preparation."""

    name: str
    augmentation: Augmentation
    channels: tuple[int, ...] = (0,)
    prepare: Callable[[Sample], Sample] | None = None
    title: str | None = None  # defaults to repr(augmentation)


def build_specs() -> list[Spec]:
    """All augmentations at probability 1 (default parameters) plus the default pipeline."""
    both = (0, 1)
    return [
        Spec("zoom", Zoom(prob=1.0)),
        Spec("rotation", Rotation(prob=1.0)),
        Spec("cutout", Cutout(prob=1.0)),
        Spec("mirror", Mirror(prob=1.0)),
        Spec("min_box_extent", MinBoxExtent(), prepare=add_flat_box),
        Spec("gaussian_noise", GaussianNoise(prob=1.0), both),
        Spec("gaussian_blur", GaussianBlur(prob=1.0), both),
        Spec("multiplicative_brightness", MultiplicativeBrightness(prob=1.0), both),
        Spec("additive_brightness", AdditiveBrightness(prob=1.0), both),
        Spec("contrast", Contrast(prob=1.0), both),
        Spec("low_resolution", LowResolution(prob=1.0), both),
        Spec("gamma", Gamma(prob=1.0), both),
        Spec("gin", GIN(prob=1.0), both),
        Spec("gin_per_channel", GIN(prob=1.0, synchronize_channels=False), both),
        Spec("channel_dropout", ChannelDropout(probabilities=(0.5, 0.5)), both),
        Spec(
            "pipeline",
            Pipeline(gin=GIN(prob=0.3), channel_dropout=ChannelDropout(probabilities=(0.1, 0.1))),
            both,
            title="Pipeline with default parameters (GIN prob 0.3, channel dropout 0.1)",
        ),
    ]


# ------------------------------------------------------------------------------------- plotting


def _to_numpy(tensor: torch.Tensor | None) -> np.ndarray | None:
    return None if tensor is None else tensor.detach().cpu().numpy()


def _draw_slice(
    ax: Axes,
    plane: str,
    index: int,
    volume: np.ndarray,
    limits: tuple[float, float],
    boxes: np.ndarray | None,
    labels: np.ndarray | None,
    masks: np.ndarray | None,
) -> None:
    """Draw one slice of ``volume`` (D, H, W) with the boxes and masks that intersect it."""
    # plane -> (slice, mask slice, box axis intersected, box columns drawn as (x1, y1, x2, y2))
    if plane == "axial":
        image = volume[index]
        mask_slices = None if masks is None else masks[:, index]
        axis, cols = 2, (0, 1, 3, 4)
    elif plane == "coronal":
        image = volume[:, index, :]
        mask_slices = None if masks is None else masks[:, :, index, :]
        axis, cols = 1, (0, 2, 3, 5)
    else:  # sagittal
        image = volume[:, :, index]
        mask_slices = None if masks is None else masks[:, :, :, index]
        axis, cols = 0, (1, 2, 4, 5)

    ax.imshow(image, cmap="gray", vmin=limits[0], vmax=limits[1], interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    if boxes is None or labels is None:
        return
    for i, (box, label) in enumerate(zip(boxes, labels, strict=True)):
        color = LABEL_COLORS.get(int(label), "tab:orange")
        if mask_slices is not None and mask_slices[i].any():
            ax.contour(mask_slices[i], levels=[0.5], colors=color, linewidths=0.7)
        if box[axis] <= index + 0.5 < box[axis + 3]:  # pixel centre inside the box
            x1, y1, x2, y2 = (box[c] for c in cols)
            ax.add_patch(
                plt.Rectangle(
                    (x1 - 0.5, y1 - 0.5), x2 - x1, y2 - y1, fill=False, ec=color, lw=1.0, ls="--"
                )
            )


def render(
    spec: Spec,
    base: Sample,
    n_samples: int,
    seed: int,
    out_path: Path,
    dpi: int,
) -> None:
    """Apply the augmentation ``n_samples`` times and save the figure."""
    sample = spec.prepare(base) if spec.prepare else base
    rows: list[tuple[str, Sample]] = [("original", sample)]
    for i in range(n_samples):
        torch.manual_seed(seed + i)
        rows.append((f"sample {i + 1}", spec.augmentation.apply(*sample.clone())))  # works in place

    _, D, H, W = sample.image.shape
    n_original = 0 if sample.boxes is None else len(sample.boxes)
    views = [("axial", int(f * D)) for f in AXIAL_FRACTIONS]
    views += [("coronal", int(CORONAL_FRACTION * H)), ("sagittal", int(SAGITTAL_FRACTION * W))]

    n_rows = len(rows) * len(spec.channels)
    title = textwrap.fill(spec.title or repr(spec.augmentation), width=170)
    header = 0.55 + 0.14 * title.count("\n")  # inches reserved for the title
    fig, axes = plt.subplots(
        n_rows,
        len(views) + 1,
        figsize=(2.0 * len(views) + 2.6, 1.85 * n_rows + header),
        gridspec_kw={"width_ratios": [1] * len(views) + [1.3]},
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.1, right=0.99, top=1 - header / (1.85 * n_rows + header), bottom=0.02
    )
    fig.suptitle(title, fontsize=7, y=0.998, va="top")

    original_image = _to_numpy(sample.image)
    assert original_image is not None
    row = 0
    for channel in spec.channels:
        reference = original_image[channel]
        lo, hi = float(reference.min()), float(reference.max())
        pad = 0.25 * (hi - lo)
        for label, current in rows:
            volume = _to_numpy(current.image)
            assert volume is not None
            boxes, labels, masks = (
                _to_numpy(t) for t in (current.boxes, current.labels, current.masks)
            )
            for col, (plane, index) in enumerate(views):
                _draw_slice(
                    axes[row, col], plane, index, volume[channel], (lo, hi), boxes, labels, masks
                )
                if row == 0:
                    axes[row, col].set_title(f"{plane} {index}", fontsize=8)
            n_boxes = "" if boxes is None else f"\nboxes {len(boxes)}/{n_original}"
            axes[row, 0].set_ylabel(f"ch{channel}\n{label}{n_boxes}", fontsize=7)

            hist = axes[row, len(views)]
            hist.hist(reference.ravel(), bins=60, range=(lo - pad, hi + pad), histtype="step",
                      color="gray", log=True)  # fmt: skip
            hist.hist(volume[channel].ravel(), bins=60, range=(lo - pad, hi + pad), histtype="step",
                      color="tab:blue", log=True)  # fmt: skip
            hist.tick_params(labelsize=6)
            hist.set_ylim(bottom=1)
            if row == 0:
                hist.set_title("histogram (gray: original)", fontsize=8)
            row += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    plt.switch_backend("Agg")  # render to files only, never open a window
    specs = build_specs()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--out", type=Path, default=Path("augmentation_samples"), help="output folder"
    )
    parser.add_argument("--samples", type=int, default=4, help="random samples per augmentation")
    parser.add_argument("--seed", type=int, default=0, help="seed of the first sample")
    parser.add_argument("--device", default="cpu", help="'cpu' or 'cuda'")
    parser.add_argument("--dpi", type=int, default=110)
    parser.add_argument("--only", nargs="+", metavar="NAME", help="render only these augmentations")
    parser.add_argument("--list", action="store_true", help="list augmentation names and exit")
    args = parser.parse_args()

    names = [spec.name for spec in specs]
    if args.list:
        print("\n".join(names))
        return
    unknown = set(args.only or []) - set(names)
    if unknown:
        parser.error(f"unknown augmentation(s) {sorted(unknown)}; choose from {names}")

    base = make_phantom(torch.device(args.device))
    for spec in specs:
        if args.only and spec.name not in args.only:
            continue
        path = args.out / f"{spec.name}.png"
        render(spec, base, args.samples, args.seed, path, args.dpi)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
