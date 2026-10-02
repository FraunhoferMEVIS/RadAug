"""Random zoom with random crop (zoom in) or random placement on a canvas (zoom out)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F  # noqa: N812

from radaug import _random as rnd
from radaug._boxes import filter_targets
from radaug.base import Augmentation, Sample, check_probability, check_targets


@dataclass(frozen=True)
class ZoomConfig:
    """Configuration of :class:`Zoom`.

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


class Zoom(Augmentation):
    """Rescale the volume and crop or pad it back to its original shape.

    Per axis, a zoom-in randomly crops the enlarged volume and a zoom-out randomly places the
    shrunken volume on a canvas of the original shape. Boxes are scaled and shifted accordingly,
    clamped to the image, and dropped when their centre leaves the image (see ``center_margin``).
    The image is resized trilinearly, masks with nearest-exact interpolation.
    """

    def __init__(self, config: ZoomConfig | None = None) -> None:
        self.config = config or ZoomConfig()

    def apply(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ) -> Sample:
        """Zoom the image and update the targets; see :class:`Zoom`."""
        check_targets(image, boxes, labels, masks)
        cfg = self.config
        if not rnd.chance(cfg.prob):
            return Sample(image, boxes, labels, masks)

        size = tuple(image.shape[1:])  # (D, H, W)
        if cfg.uniform:
            factors = (rnd.uniform(cfg.min_zoom, cfg.max_zoom),) * 3
        else:
            factors = tuple(rnd.uniform(cfg.min_zoom, cfg.max_zoom) for _ in range(3))

        zoomed = _resize(image, factors, "trilinear")
        new_size = tuple(zoomed.shape[1:])
        if min(new_size) < 1:
            msg = f"zoom factors {factors} shrink the volume {size} to {new_size}"
            raise ValueError(msg)

        crop, pad = [], []
        for new, old in zip(new_size, size, strict=True):
            crop.append(rnd.randint(0, new - old) if new >= old else 0)
            pad.append(rnd.randint(0, old - new) if new < old else 0)

        fill: float | None = None
        if (
            any(new < old for new, old in zip(new_size, size, strict=True))
            and cfg.padding == "constant"
        ):
            fill = float(image.min().item()) if cfg.fill_value is None else cfg.fill_value
        out_image = _place(zoomed, crop, pad, size, fill)

        out_masks = masks
        if masks is not None:
            resized = _resize(masks, factors, "nearest-exact")
            out_masks = _place(resized, crop, pad, size, 0.0).to(masks.dtype)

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
        keep = ((centers >= -cfg.center_margin) & (centers <= limit[:3] + cfg.center_margin)).all(
            dim=1
        )
        new_boxes = torch.minimum(new_boxes.clamp(min=0), limit)
        return filter_targets(keep, out_image, new_boxes, labels, out_masks)


def _resize(tensor: torch.Tensor, factors: tuple[float, ...], mode: str) -> torch.Tensor:
    """Resize ``(K, D, H, W)`` by per-axis ``factors``; output size is ``floor(size * factor)``."""
    source = tensor if tensor.is_floating_point() else tensor.float()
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
