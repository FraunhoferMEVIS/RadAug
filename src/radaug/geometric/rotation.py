"""Random 3D rotation of the image, instance masks and boxes."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812

from radaug import _random as rnd
from radaug._boxes import MASK_CHUNK, filter_targets
from radaug.base import Augmentation, Sample, check_probability, check_range, check_targets


@dataclass(frozen=True, kw_only=True)
class Rotation(Augmentation):
    """Rotate the volume by independent random angles around the x, y and z axes.

    The rotation is about the volume centre with ``R = Rz @ Ry @ Rx`` acting on ``(x, y, z)``
    voxel coordinates, so it is a rigid rotation even for non-cubic volumes. The image is
    resampled bilinearly and masks with nearest neighbour. Box corners are rotated and replaced
    by their axis-aligned bounding box.

    Attributes:
        prob: Probability of applying the rotation.
        angle_x: ``(min, max)`` rotation angle in degrees around the x (W) axis.
        angle_y: ``(min, max)`` rotation angle in degrees around the y (H) axis.
        angle_z: ``(min, max)`` rotation angle in degrees around the z (D) axis.
        keep_box_volume: Rescale the axis-aligned box of the rotated corners (about its centre)
            so that it keeps the volume of the original box.
        fill_value: Value of voxels rotated in from outside; ``None`` uses the image minimum.
        min_box_extent: Boxes whose extent is not larger than this (in voxels) along any axis are
            dropped after the rotation.
    """

    prob: float = 0.2
    angle_x: tuple[float, float] = (-15.0, 15.0)
    angle_y: tuple[float, float] = (-15.0, 15.0)
    angle_z: tuple[float, float] = (-15.0, 15.0)
    keep_box_volume: bool = True
    fill_value: float | None = None
    min_box_extent: float = 1.0

    def __post_init__(self) -> None:
        check_probability("prob", self.prob)
        for name in ("angle_x", "angle_y", "angle_z"):
            check_range(name, getattr(self, name))

    def apply(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ) -> Sample:
        """Rotate the image and update the targets; see :class:`Rotation`."""
        check_targets(image, boxes, labels, masks)
        if not rnd.chance(self.prob):
            return Sample(image, boxes, labels, masks)

        angles = [math.radians(rnd.uniform(*r)) for r in (self.angle_x, self.angle_y, self.angle_z)]
        rotation = _rotation_matrix(*angles)  # float64, CPU
        _, D, H, W = image.shape
        extent_xyz = torch.tensor([W, H, D], dtype=torch.float64)

        # Sampling grid in normalised coordinates n = (p - c) / s: the voxel-space map
        # p_src - c = R^T (p_out - c) becomes S^-1 R^T S there.
        half = (extent_xyz - 1).clamp(min=1) / 2
        linear = rotation.T * half[None, :] / half[:, None]
        grid = _sampling_grid(linear.tolist(), (D, H, W), image.dtype, image.device)

        # Constant fill by shifting the image so that the fill value becomes 0 (the padding value
        # of grid_sample). The input is used as scratch space: it is shifted in place and is not
        # restored, as the original is not needed after the augmentation.
        fill = float(image.min().item()) if self.fill_value is None else self.fill_value
        if fill != 0.0:
            image.sub_(fill)
        out_image = F.grid_sample(
            image[None], grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )[0]
        if fill != 0.0:
            out_image.add_(fill)

        out_masks = masks
        if masks is not None:  # in place, in chunks to limit the float temporaries
            for start in range(0, masks.shape[0], MASK_CHUNK):
                block = masks[start : start + MASK_CHUNK]
                # The masks may live on another device than the image (e.g. CPU masks): they are
                # resampled on the device of the image and copied back.
                sampled = F.grid_sample(
                    block[None].to(device=image.device, dtype=image.dtype), grid, mode="nearest",
                    padding_mode="zeros", align_corners=True,
                )[0]  # fmt: skip
                block.copy_(sampled > 0.5)

        if boxes is None:
            return Sample(out_image, boxes, labels, out_masks)

        new_boxes = _rotate_boxes(boxes, rotation, extent_xyz, self.keep_box_volume)
        keep = ((new_boxes[:, 3:] - new_boxes[:, :3]) > self.min_box_extent).all(dim=1)
        return filter_targets(keep, out_image, new_boxes, labels, out_masks)


def _sampling_grid(
    matrix: list[list[float]], shape: tuple[int, int, int], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Equivalent of ``F.affine_grid(matrix, align_corners=True)``, but faster and more accurate.

    ``grid[0, d, h, w] = matrix @ (x_w, y_h, z_d)`` is computed in float32 as a broadcast sum of
    three short vectors and only then stored in ``dtype``. Building it with ``affine_grid`` directly
    in half precision is slower and roughly twice as inaccurate; ``grid_sample`` requires the grid
    to have the image dtype.
    """

    def axis(n: int) -> torch.Tensor:  # normalised voxel coordinates, 0 for a single voxel
        return torch.linspace(-1, 1, n, device=device) if n > 1 else torch.zeros(1, device=device)

    D, H, W = shape
    x, y, z = axis(W), axis(H), axis(D)
    grid = torch.empty(1, D, H, W, 3, dtype=dtype, device=device)
    for i, (mx, my, mz) in enumerate(matrix):
        in_plane = (mx * x)[None, :] + (my * y)[:, None]  # (H, W)
        grid[0, ..., i] = in_plane[None] + (mz * z)[:, None, None]
    return grid


def _rotation_matrix(ax: float, ay: float, az: float) -> torch.Tensor:
    """Return ``Rz @ Ry @ Rx`` (float64) for angles in radians."""
    cx, sx, cy, sy, cz, sz = (
        math.cos(ax),
        math.sin(ax),
        math.cos(ay),
        math.sin(ay),
        math.cos(az),
        math.sin(az),
    )
    rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float64)
    ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float64)
    rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=torch.float64)
    return rz @ ry @ rx


def _rotate_boxes(
    boxes: torch.Tensor,
    rotation: torch.Tensor,
    extent_xyz: torch.Tensor,
    keep_volume: bool,
) -> torch.Tensor:
    """Rotate box corners about the volume centre and return their clamped bounding boxes."""
    rot = rotation.to(dtype=boxes.dtype, device=boxes.device)
    size = extent_xyz.to(dtype=boxes.dtype, device=boxes.device)
    center = (size - 1) / 2
    max_coord = size - 1

    bits = torch.tensor(
        list(itertools.product((0, 1), repeat=3)), dtype=boxes.dtype, device=boxes.device
    )  # (8, 3)
    low, wh = boxes[:, :3], boxes[:, 3:] - boxes[:, :3]
    corners = low[:, None, :] + bits[None] * wh[:, None, :]  # (N, 8, 3)
    corners = (corners - center) @ rot.T + center

    new_low = torch.minimum(corners.amin(dim=1).clamp(min=0), max_coord)
    new_high = torch.minimum(corners.amax(dim=1).clamp(min=0), max_coord)
    if keep_volume:
        old_volume = wh.clamp(min=0).prod(dim=1)
        new_volume = (new_high - new_low).prod(dim=1)
        scale = ((old_volume + 1e-6) / (new_volume + 1e-6)).clamp(min=0) ** (1 / 3)
        mid = (new_low + new_high) / 2
        half = (new_high - new_low) / 2 * scale[:, None]
        new_low = torch.minimum((mid - half).clamp(min=0), max_coord)
        new_high = torch.minimum((mid + half).clamp(min=0), max_coord)
    return torch.cat([new_low, new_high], dim=1)
