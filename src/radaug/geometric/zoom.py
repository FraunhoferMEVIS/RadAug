"""Random zoom with random crop (zoom in) or random placement on a canvas (zoom out)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F  # noqa: N812

from radaug import _random as rnd
from radaug._boxes import MASK_CHUNK, filter_targets
from radaug.base import Augmentation, Sample, check_probability, check_targets


@dataclass(frozen=True, kw_only=True)
class Zoom(Augmentation):
    """Rescale the volume and crop or pad it back to its original shape.

    Per axis, a zoom-in randomly crops the enlarged volume and a zoom-out randomly places the
    shrunken volume on a canvas of the original shape. Boxes are scaled and shifted accordingly,
    clamped to the image, and dropped when their centre leaves the image (see ``center_margin``).
    The image is resized trilinearly, masks with nearest-exact interpolation. The result has a
    different size, so new tensors are returned (nothing can be done in place). An axis is never
    shrunk below one voxel, so thin volumes (such as a single slice) are zoomed less than drawn.

    Attributes:
        prob: Probability of applying the zoom.
        min_zoom: Lower bound of the zoom factor (> 0).
        max_zoom: Upper bound of the zoom factor.
        uniform: Use one factor for all axes (``True``) or an independent factor per axis.
        padding: Content of the area exposed when zooming out: ``"constant"`` or ``"random"``
            (uniform noise within the value range of the zoomed image).
        fill_value: Value of the constant padding; ``None`` uses the minimum of the image.
        center_margin: Boxes are dropped when their centre ends up more than this many voxels
            outside the image.
    """

    prob: float = 0.5
    min_zoom: float = 0.65
    max_zoom: float = 1.5
    uniform: bool = False
    padding: Literal["constant", "random"] = "constant"
    fill_value: float | None = None
    center_margin: float = 8.0

    def __post_init__(self) -> None:
        check_probability("prob", self.prob)
        if not 0 < self.min_zoom <= self.max_zoom:
            msg = f"need 0 < min_zoom <= max_zoom, got {self.min_zoom}, {self.max_zoom}"
            raise ValueError(msg)
        if self.padding not in ("constant", "random"):
            msg = f"padding must be 'constant' or 'random', got {self.padding!r}"
            raise ValueError(msg)

    def apply(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ) -> Sample:
        """Zoom the image and update the targets; see :class:`Zoom`."""
        check_targets(image, boxes, labels, masks)
        if not rnd.chance(self.prob):
            return Sample(image, boxes, labels, masks)

        size = tuple(image.shape[1:])  # (D, H, W)
        if self.uniform:
            factors = (rnd.uniform(self.min_zoom, self.max_zoom),) * 3
        else:
            factors = tuple(rnd.uniform(self.min_zoom, self.max_zoom) for _ in range(3))

        # A zoomed axis must keep at least one voxel: thin volumes (e.g. a single slice) cannot be
        # shrunk below their size, so the factor of such an axis is raised to just above 1 / size.
        factors = tuple(max(f, (1 + 1e-6) / n) for f, n in zip(factors, size, strict=True))

        zoomed = _resize(image, factors, "trilinear")
        new_size = tuple(zoomed.shape[1:])

        crop, pad = [], []
        for new, old in zip(new_size, size, strict=True):
            crop.append(rnd.randint(0, new - old) if new >= old else 0)
            pad.append(rnd.randint(0, old - new) if new < old else 0)

        fill: float | None = None
        if (
            any(new < old for new, old in zip(new_size, size, strict=True))
            and self.padding == "constant"
        ):
            fill = float(image.min().item()) if self.fill_value is None else self.fill_value
        out_image = _place(zoomed, crop, pad, size, fill)

        out_masks = None
        if masks is not None:  # in chunks to limit the float temporaries of the resampling
            out_masks = torch.empty_like(masks)
            for start in range(0, masks.shape[0], MASK_CHUNK):
                block = masks[start : start + MASK_CHUNK]
                resized = _resize(block, factors, "nearest-exact")
                out_masks[start : start + MASK_CHUNK] = _place(resized, crop, pad, size, 0.0)

        if boxes is None:
            return Sample(out_image, boxes, labels, out_masks)

        # Boxes are (x, y, z) == reversed (D, H, W).
        scale = [factors[2], factors[1], factors[0]]
        shift = [pad[i] - crop[i] for i in (2, 1, 0)]
        extent = [size[2], size[1], size[0]]
        dtype, dev = boxes.dtype, boxes.device
        new_boxes = boxes * torch.tensor(scale * 2, dtype=dtype, device=dev)
        new_boxes = new_boxes + torch.tensor(shift * 2, dtype=dtype, device=dev)
        limit = torch.tensor(extent * 2, dtype=dtype, device=dev)

        centers = (new_boxes[:, :3] + new_boxes[:, 3:]) / 2
        inside = (centers >= -self.center_margin) & (centers <= limit[:3] + self.center_margin)
        new_boxes = torch.minimum(new_boxes.clamp(min=0), limit)
        return filter_targets(inside.all(dim=1), out_image, new_boxes, labels, out_masks)


def _resize(tensor: torch.Tensor, factors: tuple[float, ...], mode: str) -> torch.Tensor:
    """Resize ``(K, D, H, W)`` by per-axis ``factors``; output size is ``floor(size * factor)``."""
    nearest = mode == "nearest-exact"
    if tensor.is_floating_point() or (nearest and tensor.dtype == torch.uint8):
        source = tensor  # uint8 masks are resized natively, without a float copy
    elif nearest and tensor.dtype == torch.bool:  # bool is not supported by the kernels
        source = tensor.view(torch.uint8)
    else:
        source = tensor.float()
    kwargs = {"align_corners": False} if mode == "trilinear" else {}
    return F.interpolate(
        source[None], scale_factor=factors, mode=mode, recompute_scale_factor=False, **kwargs
    )[0]


def _place(
    tensor: torch.Tensor,
    crop: list[int],
    pad: list[int],
    size: tuple[int, ...],
    fill: float | None,
) -> torch.Tensor:
    """Crop ``tensor`` at ``crop`` offsets and/or paste it at ``pad`` offsets on a ``size`` canvas.

    ``fill=None`` fills the exposed canvas with noise in the value range of ``tensor``.
    """
    extent = [min(new, old) for new, old in zip(tensor.shape[1:], size, strict=True)]
    window = tuple(slice(c, c + e) for c, e in zip(crop, extent, strict=True))
    cropped = tensor[(slice(None), *window)]
    if tuple(extent) == tuple(size):
        return cropped.contiguous()

    shape = (tensor.shape[0], *size)
    if fill is None:
        low, high = torch.aminmax(cropped)
        canvas = torch.rand(shape, dtype=tensor.dtype, device=tensor.device) * (high - low) + low
    else:
        canvas = torch.full(shape, fill, dtype=tensor.dtype, device=tensor.device)
    target = tuple(slice(p, p + e) for p, e in zip(pad, extent, strict=True))
    canvas[(slice(None), *target)] = cropped
    return canvas
