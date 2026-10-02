from __future__ import annotations

import pytest
import torch

from radaug import (
    Cutout,
    CutoutConfig,
    MinBoxExtent,
    Mirror,
    MirrorConfig,
    Rotation,
    RotationConfig,
    Zoom,
    ZoomConfig,
)


@pytest.fixture
def patched(monkeypatch):
    """Patch the random draws used by the geometric augmentations."""

    def patch(*, chance=lambda p: True, uniform=lambda lo, hi: lo, randint=lambda lo, hi: lo):
        from radaug import _random

        monkeypatch.setattr(_random, "chance", chance)
        monkeypatch.setattr(_random, "uniform", uniform)
        monkeypatch.setattr(_random, "randint", randint)

    return patch


def test_zoom_out_constant_padding_updates_boxes(patched) -> None:
    patched(uniform=lambda lo, hi: 0.5, randint=lambda lo, hi: 1)
    image = torch.arange(64, dtype=torch.float32).reshape(1, 4, 4, 4)
    boxes = torch.tensor([[1.0, 1, 1, 3, 3, 3]])
    out = Zoom(ZoomConfig(prob=1.0)).apply(image, boxes)
    assert out.image.shape == (1, 4, 4, 4)
    assert torch.allclose(out.boxes, torch.tensor([[1.5, 1.5, 1.5, 2.5, 2.5, 2.5]]))
    assert out.image[0, 0, 0, 0] == image.min()  # padded with the image minimum
    assert out.image[0, 1:3, 1:3, 1:3].min() > image.min()  # zoomed content sits at offset 1


def test_zoom_out_custom_fill_value(patched) -> None:
    patched(uniform=lambda lo, hi: 0.5, randint=lambda lo, hi: 0)
    out = Zoom(ZoomConfig(prob=1.0, fill_value=-7.0)).apply(torch.ones(1, 4, 4, 4))
    assert out.image[0, 3, 3, 3] == -7.0
    assert out.image[0, 0, 0, 0] == 1.0


def test_zoom_in_crops_and_drops_boxes(patched) -> None:
    patched(uniform=lambda lo, hi: 2.0, randint=lambda lo, hi: hi)  # crop at the far end
    image = torch.zeros(1, 8, 8, 8)
    boxes = torch.tensor([[0.0, 0, 0, 2, 2, 2], [6.0, 6, 6, 8, 8, 8]])
    labels = torch.tensor([1, 2])
    masks = torch.zeros(2, 8, 8, 8, dtype=torch.uint8)
    masks[0, :2, :2, :2] = 1
    masks[1, 6:, 6:, 6:] = 1
    cfg = ZoomConfig(prob=1.0, min_zoom=2.0, max_zoom=2.0, center_margin=0.0)
    out = Zoom(cfg).apply(image, boxes, labels, masks)
    # zoomed 16^3, cropped at offset 8: second box -> [4, 4, 4, 8, 8, 8], first box is outside
    assert out.labels.tolist() == [2]
    assert torch.allclose(out.boxes, torch.tensor([[4.0, 4, 4, 8, 8, 8]]))
    assert out.masks.shape == (1, 8, 8, 8)
    assert out.masks.dtype == torch.uint8
    assert out.masks[0, 4:, 4:, 4:].all()
    assert not out.masks[0, :4].any()


def test_rotation_zero_angle_is_identity(sample) -> None:
    cfg = RotationConfig(prob=1.0, angle_x=(0, 0), angle_y=(0, 0), angle_z=(0, 0))
    out = Rotation(cfg).apply(**sample)
    assert torch.allclose(out.image, sample["image"], atol=1e-5)
    assert torch.allclose(out.boxes, sample["boxes"])
    assert torch.equal(out.masks, sample["masks"])


def test_rotation_is_consistent_for_non_cubic_volumes(device) -> None:
    """The rotated block and the rotated box must agree even if D, H and W differ."""
    image = torch.zeros(1, 24, 40, 32, device=device)
    box = torch.tensor([[8.0, 12, 6, 24, 28, 18]], device=device)  # x, y, z
    image[0, 6:18, 12:28, 8:24] = 1.0
    cfg = RotationConfig(
        prob=1.0, angle_x=(0, 0), angle_y=(0, 0), angle_z=(30, 30), keep_box_volume=False,
        fill_value=0.0,
    )  # fmt: skip
    out = Rotation(cfg).apply(image, box)
    inside = torch.nonzero(out.image[0] > 0.5)  # (z, y, x)
    low = inside.min(dim=0).values.flip(0).float()
    high = inside.max(dim=0).values.flip(0).float() + 1
    expected = out.boxes[0]
    assert torch.allclose(torch.cat([low, high]), expected, atol=1.5), (low, high, expected)


def test_rotation_keep_box_volume_and_filter(patched) -> None:
    patched(uniform=lambda lo, hi: hi)
    boxes = torch.tensor([[10.0, 10, 10, 20, 20, 20], [0.0, 0, 0, 0.5, 8, 8]])
    labels = torch.tensor([1, 2])
    cfg = RotationConfig(prob=1.0, angle_x=(0, 0), angle_y=(0, 0), angle_z=(45, 45))
    out = Rotation(cfg).apply(torch.zeros(1, 32, 32, 32), boxes, labels)
    assert out.labels.tolist() == [1]
    volume = (out.boxes[0, 3:] - out.boxes[0, :3]).prod()
    assert torch.isclose(volume, torch.tensor(1000.0), rtol=1e-2)


def test_rotation_without_targets_still_rotates(patched) -> None:
    patched(uniform=lambda lo, hi: 90.0 if hi == 90 else 0.0)
    image = torch.zeros(1, 9, 9, 9)
    image[0, 4, 4, 7] = 1.0
    cfg = RotationConfig(prob=1.0, angle_x=(0, 0), angle_y=(0, 0), angle_z=(90, 90), fill_value=0.0)
    out = Rotation(cfg).apply(image)
    assert out.image.argmax() != image.argmax()


def test_mirror_flips_everything(patched) -> None:
    patched()
    image = torch.arange(10 * 8 * 6, dtype=torch.float32).reshape(1, 10, 8, 6)
    boxes = torch.tensor([[1.0, 2, 3, 4, 6, 8]])
    masks = torch.zeros(1, 10, 8, 6, dtype=torch.bool)
    masks[0, 3:8, 2:6, 1:4] = True
    out = Mirror(MirrorConfig(prob=1.0)).apply(image, boxes, torch.tensor([1]), masks)
    assert torch.equal(out.image, image.flip(1, 2, 3))
    assert torch.equal(out.masks, masks.flip(1, 2, 3))
    assert torch.allclose(out.boxes, torch.tensor([[2.0, 2, 2, 5, 6, 7]]))
    assert out.masks[0][tuple(slice(a, b) for a, b in ((2, 7), (2, 6), (2, 5)))].all()


def test_mirror_single_axis(patched) -> None:
    flips = iter(
        [True, False, False, True]
    )  # gate, x, y, z? -> gate True, x False, y False, z True
    patched(chance=lambda p: next(flips))
    image = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    out = Mirror(MirrorConfig(prob=1.0)).apply(image)
    assert torch.equal(out.image, image.flip(1))


def test_mirror_restricted_axes(patched) -> None:
    patched()
    image = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    out = Mirror(MirrorConfig(prob=1.0, axes=("x",))).apply(image)
    assert torch.equal(out.image, image.flip(3))
    with pytest.raises(ValueError):
        MirrorConfig(axes=("w",))


def test_cutout_removes_covered_boxes(patched) -> None:
    patched(randint=lambda lo, hi: hi, uniform=lambda lo, hi: hi)
    image = torch.zeros(1, 8, 8, 8)
    image[0, 0, 0, 0] = 5.0  # makes the max 5 -> cutout fill value
    boxes = torch.tensor([[5.0, 5, 5, 7, 7, 7], [0.0, 0, 0, 3, 3, 3]])
    masks = torch.zeros(2, 8, 8, 8, dtype=torch.uint8)
    out = Cutout(CutoutConfig(prob=1.0, params=((1.0, 1),))).apply(
        image, boxes, torch.tensor([1, 2]), masks
    )
    assert out.labels.tolist() == [2]
    assert out.masks.shape[0] == 1
    assert (out.image[:, 4:, 4:, 4:] == 5.0).all()
    assert image[0, 4, 4, 4] == 0.0  # input untouched


def test_cutout_tiny_volume_does_not_crash() -> None:
    out = Cutout(CutoutConfig(prob=1.0)).apply(torch.zeros(1, 1, 2, 3))
    assert out.image.shape == (1, 1, 2, 3)


def test_min_box_extent_grows_thin_boxes() -> None:
    boxes = torch.tensor([[2.0, 2, 2, 2, 5, 9], [0.0, 0, 0, 4, 4, 4]])
    out = MinBoxExtent().apply(torch.zeros(1, 10, 10, 10), boxes)
    assert torch.allclose(out.boxes, torch.tensor([[1.5, 2, 2, 2.5, 5, 9], [0.0, 0, 0, 4, 4, 4]]))
