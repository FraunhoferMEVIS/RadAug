from __future__ import annotations

import pytest
import torch

from radaug import (
    Cutout,
    MinBoxExtent,
    Mirror,
    Rotation,
    Zoom,
)
from tests.conftest import clone_sample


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
    out = Zoom(prob=1.0).apply(image, boxes)
    assert out.image.shape == (1, 4, 4, 4)
    assert torch.allclose(out.boxes, torch.tensor([[1.5, 1.5, 1.5, 2.5, 2.5, 2.5]]))
    assert out.image[0, 0, 0, 0] == image.min()  # padded with the image minimum
    assert out.image[0, 1:3, 1:3, 1:3].min() > image.min()  # zoomed content sits at offset 1


def test_zoom_out_custom_fill_value(patched) -> None:
    patched(uniform=lambda lo, hi: 0.5, randint=lambda lo, hi: 0)
    out = Zoom(prob=1.0, fill_value=-7.0).apply(torch.ones(1, 4, 4, 4))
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
    aug = Zoom(prob=1.0, min_zoom=2.0, max_zoom=2.0, center_margin=0.0)
    out = aug.apply(image, boxes, labels, masks)
    # zoomed 16^3, cropped at offset 8: second box -> [4, 4, 4, 8, 8, 8], first box is outside
    assert out.labels.tolist() == [2]
    assert torch.allclose(out.boxes, torch.tensor([[4.0, 4, 4, 8, 8, 8]]))
    assert out.masks.shape == (1, 8, 8, 8)
    assert out.masks.dtype == torch.uint8
    assert out.masks[0, 4:, 4:, 4:].all()
    assert not out.masks[0, :4].any()


def test_rotation_zero_angle_is_identity(sample) -> None:
    expected = clone_sample(sample)
    aug = Rotation(prob=1.0, angle_x=(0, 0), angle_y=(0, 0), angle_z=(0, 0))
    out = aug.apply(**sample)
    assert torch.allclose(out.image, expected["image"], atol=1e-5)
    assert torch.allclose(out.boxes, expected["boxes"])
    assert torch.equal(out.masks, expected["masks"])


def test_rotation_masks_are_rotated_in_place(sample) -> None:
    masks = sample["masks"]
    out = Rotation(prob=1.0, angle_z=(30, 30)).apply(**sample)
    assert out.masks.data_ptr() == masks.data_ptr()
    assert out.masks.dtype == torch.uint8


def test_rotation_is_consistent_for_non_cubic_volumes(device) -> None:
    """The rotated block and the rotated box must agree even if D, H and W differ."""
    image = torch.zeros(1, 24, 40, 32, device=device)
    box = torch.tensor([[8.0, 12, 6, 24, 28, 18]], device=device)  # x, y, z
    image[0, 6:18, 12:28, 8:24] = 1.0
    aug = Rotation(
        prob=1.0, angle_x=(0, 0), angle_y=(0, 0), angle_z=(30, 30), keep_box_volume=False,
        fill_value=0.0,
    )  # fmt: skip
    out = aug.apply(image, box)
    inside = torch.nonzero(out.image[0] > 0.5)  # (z, y, x)
    low = inside.min(dim=0).values.flip(0).float()
    high = inside.max(dim=0).values.flip(0).float() + 1
    expected = out.boxes[0]
    assert torch.allclose(torch.cat([low, high]), expected, atol=1.5), (low, high, expected)


def test_rotation_keep_box_volume_and_filter(patched) -> None:
    patched(uniform=lambda lo, hi: hi)
    boxes = torch.tensor([[10.0, 10, 10, 20, 20, 20], [0.0, 0, 0, 0.5, 8, 8]])
    labels = torch.tensor([1, 2])
    aug = Rotation(prob=1.0, angle_x=(0, 0), angle_y=(0, 0), angle_z=(45, 45))
    out = aug.apply(torch.zeros(1, 32, 32, 32), boxes, labels)
    assert out.labels.tolist() == [1]
    volume = (out.boxes[0, 3:] - out.boxes[0, :3]).prod()
    assert torch.isclose(volume, torch.tensor(1000.0), rtol=1e-2)


def test_rotation_without_targets_still_rotates(patched) -> None:
    patched(uniform=lambda lo, hi: 90.0 if hi == 90 else 0.0)
    image = torch.zeros(1, 9, 9, 9)
    image[0, 4, 4, 7] = 1.0
    aug = Rotation(prob=1.0, angle_x=(0, 0), angle_y=(0, 0), angle_z=(90, 90), fill_value=0.0)
    out = aug.apply(image)
    assert out.image.argmax() != image.argmax()


def test_mirror_flips_everything(patched) -> None:
    patched()
    image = torch.arange(10 * 8 * 6, dtype=torch.float32).reshape(1, 10, 8, 6)
    boxes = torch.tensor([[1.0, 2, 3, 4, 6, 8]])
    masks = torch.zeros(1, 10, 8, 6, dtype=torch.bool)
    masks[0, 3:8, 2:6, 1:4] = True
    out = Mirror(prob=1.0).apply(image, boxes, torch.tensor([1]), masks)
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
    out = Mirror(prob=1.0).apply(image)
    assert torch.equal(out.image, image.flip(1))


def test_mirror_restricted_axes(patched) -> None:
    patched()
    image = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    out = Mirror(prob=1.0, axes=("x",)).apply(image)
    assert torch.equal(out.image, image.flip(3))
    with pytest.raises(ValueError):
        Mirror(axes=("w",))


def test_cutout_removes_covered_boxes(patched) -> None:
    patched(randint=lambda lo, hi: hi, uniform=lambda lo, hi: hi)
    image = torch.zeros(1, 8, 8, 8)
    image[0, 0, 0, 0] = 5.0  # makes the max 5 -> cutout fill value
    boxes = torch.tensor([[5.0, 5, 5, 7, 7, 7], [0.0, 0, 0, 3, 3, 3]])
    masks = torch.zeros(2, 8, 8, 8, dtype=torch.uint8)
    out = Cutout(prob=1.0, params=((1.0, 1),)).apply(image, boxes, torch.tensor([1, 2]), masks)
    assert out.labels.tolist() == [2]
    assert out.masks.shape[0] == 1
    assert (out.image[:, 4:, 4:, 4:] == 5.0).all()
    assert out.image is image  # filled in place


def test_cutout_tiny_volume_does_not_crash() -> None:
    out = Cutout(prob=1.0).apply(torch.zeros(1, 1, 2, 3))
    assert out.image.shape == (1, 1, 2, 3)


def test_min_box_extent_grows_thin_boxes() -> None:
    boxes = torch.tensor([[2.0, 2, 2, 2, 5, 9], [0.0, 0, 0, 4, 4, 4]])
    out = MinBoxExtent().apply(torch.zeros(1, 10, 10, 10), boxes)
    assert torch.allclose(out.boxes, torch.tensor([[1.5, 2, 2, 2.5, 5, 9], [0.0, 0, 0, 4, 4, 4]]))


def _many_masks(device, n=9):
    """More masks than MASK_CHUNK, so that resampling takes several chunks."""
    masks = torch.zeros(n, 12, 14, 16, dtype=torch.uint8, device=device)
    for i in range(n):
        masks[i, i % 6 : i % 6 + 4, 2 : 2 + i % 5 + 3, 3:9] = 1
    return masks


def test_zoom_chunks_masks_consistently(device) -> None:
    image = torch.randn(1, 12, 14, 16, device=device)
    masks = _many_masks(device)
    torch.manual_seed(5)
    together = Zoom(prob=1.0).apply(image.clone(), masks=masks.clone()).masks
    for i in range(len(masks)):
        torch.manual_seed(5)  # same zoom factors and crop for every mask
        alone = Zoom(prob=1.0).apply(image.clone(), masks=masks[i : i + 1].clone()).masks
        assert torch.equal(together[i : i + 1], alone), i


def test_rotation_chunks_masks_consistently(device) -> None:
    image = torch.randn(1, 12, 14, 16, device=device)
    masks = _many_masks(device)
    aug = Rotation(prob=1.0, angle_z=(20, 20), angle_x=(0, 0), angle_y=(0, 0))
    together = aug.apply(image.clone(), masks=masks.clone()).masks
    for i in range(len(masks)):
        alone = aug.apply(image.clone(), masks=masks[i : i + 1].clone()).masks
        assert torch.equal(together[i : i + 1], alone), i


@pytest.mark.parametrize("dtype", [torch.uint8, torch.bool, torch.int8, torch.float32])
def test_zoom_supports_all_mask_dtypes(dtype, device) -> None:
    image = torch.randn(1, 12, 14, 16, device=device)
    masks = _many_masks(device, n=5).to(dtype)
    torch.manual_seed(2)
    out = Zoom(prob=1.0).apply(image.clone(), masks=masks.clone()).masks
    assert out.dtype == dtype
    torch.manual_seed(2)
    reference = Zoom(prob=1.0).apply(image.clone(), masks=_many_masks(device, n=5).float()).masks
    assert torch.equal(out.float(), reference)


@pytest.mark.filterwarnings("ignore:Since version 1.3.0, affine_grid")  # unit-size grids
@pytest.mark.parametrize("shape", [(5, 7, 9), (1, 6, 4), (8, 1, 1), (12, 10, 11)])
def test_sampling_grid_equals_affine_grid(shape, device) -> None:
    from radaug.geometric.rotation import _sampling_grid

    torch.manual_seed(0)
    matrix = torch.randn(3, 3)
    theta = torch.zeros(1, 3, 4, device=device)
    theta[0, :, :3] = matrix
    reference = torch.nn.functional.affine_grid(theta, [1, 1, *shape], align_corners=True)
    grid = _sampling_grid(matrix.tolist(), shape, torch.float32, device)
    assert torch.allclose(grid, reference, atol=1e-6)
    assert _sampling_grid(matrix.tolist(), shape, torch.float16, device).dtype == torch.float16


@pytest.mark.parametrize("shape", [(1, 1, 16, 16), (1, 2, 12, 12), (2, 1, 1, 9)])
def test_zoom_handles_thin_volumes(shape, device) -> None:
    """Axes of one (or a few) voxels must not collapse to zero size, whatever the factor."""
    for seed in range(60):
        torch.manual_seed(seed)
        image = torch.randn(*shape, device=device)
        D, H, W = shape[1:]
        boxes = torch.tensor([[0.0, 0, 0, W / 2, H / 2, max(D, 1)]], device=device)
        masks = torch.ones(1, D, H, W, dtype=torch.uint8, device=device)
        out = Zoom(prob=1.0, min_zoom=0.2, max_zoom=1.5).apply(
            image, boxes, torch.tensor([1]), masks
        )
        assert out.image.shape == image.shape
        assert out.masks.shape[1:] == image.shape[1:]
        assert torch.isfinite(out.image).all()


def test_zoom_leaves_single_slice_axis_unchanged_when_shrinking(patched) -> None:
    patched(uniform=lambda lo, hi: 0.5, randint=lambda lo, hi: lo)
    image = torch.arange(16.0).reshape(1, 1, 4, 4)
    out = Zoom(prob=1.0).apply(image)
    assert out.image.shape == image.shape
    assert out.image.shape[1] == 1  # the single slice survives


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_rotation_with_masks_on_another_device() -> None:
    """Masks on the CPU are rotated (in place) although the image is on the GPU."""
    torch.manual_seed(0)
    image = torch.randn(1, 14, 16, 18, device="cuda")
    masks = torch.zeros(2, 14, 16, 18, dtype=torch.uint8)
    masks[0, 3:10, 4:12, 5:13] = 1
    reference = masks.clone().cuda()
    aug = Rotation(prob=1.0, angle_x=(0, 0), angle_y=(0, 0), angle_z=(25, 25))
    out = aug.apply(image.clone(), masks=masks)
    assert out.masks.device.type == "cpu"
    assert out.masks.data_ptr() == masks.data_ptr()
    expected = aug.apply(image.clone(), masks=reference).masks
    assert torch.equal(out.masks.cuda(), expected)
