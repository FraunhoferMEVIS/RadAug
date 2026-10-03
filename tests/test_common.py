from __future__ import annotations

import pytest
import torch

from radaug import (
    GIN,
    AdditiveBrightness,
    ChannelDropout,
    Compose,
    Contrast,
    Cutout,
    Gamma,
    GaussianBlur,
    GaussianNoise,
    LowResolution,
    MultiplicativeBrightness,
    Pipeline,
    Sample,
    Zoom,
)
from tests.conftest import always_on, clone_sample

ALL = always_on()
IDS = [f"{type(a).__name__}-{i}" for i, a in enumerate(ALL)]


@pytest.mark.parametrize("aug", ALL, ids=IDS)
def test_contract(aug, sample, device) -> None:
    for _ in range(5):
        current = clone_sample(sample)
        out = aug.apply(**current)
        assert out.image.shape == sample["image"].shape
        assert out.image.dtype == sample["image"].dtype
        assert out.image.device.type == device.type
        assert torch.isfinite(out.image).all()
        n = out.boxes.shape[0]
        assert out.labels.shape[0] == out.masks.shape[0] == n
        assert out.boxes.device.type == device.type
        assert out.masks.dtype == sample["masks"].dtype
        assert out.masks.shape[1:] == sample["image"].shape[1:]


@pytest.mark.parametrize("aug", ALL, ids=IDS)
def test_optional_targets(aug, sample) -> None:
    out = aug.apply(sample["image"])
    assert out.boxes is None
    assert out.labels is None
    assert out.masks is None
    out = aug.apply(sample["image"], masks=sample["masks"])
    assert out.masks is not None


def test_intensity_leaves_targets_untouched(sample) -> None:
    original = sample["image"].clone()
    out = GaussianNoise(prob=1.0).apply(**sample)
    assert out.boxes is sample["boxes"]
    assert out.labels is sample["labels"]
    assert out.masks is sample["masks"]
    assert not torch.equal(out.image, original)


IN_PLACE = (
    GaussianNoise,
    GaussianBlur,
    MultiplicativeBrightness,
    AdditiveBrightness,
    Contrast,
    LowResolution,
    Gamma,
    GIN,
    ChannelDropout,
    Cutout,
)


@pytest.mark.parametrize(
    "aug", [a for a in ALL if isinstance(a, IN_PLACE)], ids=lambda a: type(a).__name__
)
def test_image_is_modified_in_place(aug, sample) -> None:
    """These augmentations write into the input tensor and return that same tensor."""
    image = sample["image"]
    for _ in range(3):
        out = aug.apply(**sample)
        assert out.image.data_ptr() == image.data_ptr()
        assert out.image.shape == image.shape


def test_changes_are_visible_through_the_input(sample) -> None:
    image = sample["image"]
    original = image.clone()
    GaussianNoise(prob=1.0, sigma_range=(0.5, 0.5)).apply(image)
    assert not torch.equal(image, original)


def test_sample_clone_is_independent(sample) -> None:
    original = Sample(**sample)
    copy = original.clone()
    for before, after in zip(original, copy, strict=True):
        assert torch.equal(before, after)
        assert before.data_ptr() != after.data_ptr()
    assert Sample(sample["image"]).clone().boxes is None


def test_probability_zero_is_identity(sample) -> None:
    import dataclasses

    expected = clone_sample(sample)
    for aug in ALL:
        if not hasattr(aug, "prob"):
            continue  # MinBoxExtent and ChannelDropout have no probability
        out = dataclasses.replace(aug, prob=0.0).apply(**sample)
        assert torch.equal(out.image, expected["image"])
        assert torch.equal(out.boxes, expected["boxes"])


def test_seed_reproducibility(sample) -> None:
    pipeline = Pipeline(gin=GIN(prob=1.0))
    torch.manual_seed(123)
    first = pipeline.apply(**clone_sample(sample))
    torch.manual_seed(123)
    second = pipeline.apply(**clone_sample(sample))
    assert torch.equal(first.image, second.image)
    assert torch.equal(first.boxes, second.boxes)


def test_pipeline_keeps_targets_aligned(sample) -> None:
    pipeline = Pipeline(gin=GIN(prob=0.5))
    for seed in range(40):
        torch.manual_seed(seed)
        out = pipeline.apply(**clone_sample(sample))
        assert out.image.shape == sample["image"].shape
        assert out.boxes.shape[0] == out.labels.shape[0] == out.masks.shape[0]


def test_pipeline_structure() -> None:
    pipeline = Pipeline()
    names = [type(t).__name__ for t in pipeline.steps]
    assert names[:5] == ["Zoom", "Rotation", "Cutout", "MinBoxExtent", "Mirror"]
    assert names[-1] == "ChannelDropout"
    assert len(names) == 14
    assert len(Pipeline(zoom=None, gin=None).steps) == 12
    assert Pipeline(zoom=Zoom(prob=0.3)).steps[0].prob == 0.3
    sync = Pipeline(synchronize_channels=False)
    assert not sync.steps[5].synchronize_channels  # noise
    assert not sync.steps[12].synchronize_channels  # GIN
    assert Pipeline().steps[5].synchronize_channels
    assert Pipeline().steps[12].synchronize_channels


def test_parameters_are_keyword_only_and_immutable() -> None:
    with pytest.raises(TypeError):
        Zoom(0.5)
    zoom = Zoom(prob=0.5)
    with pytest.raises(AttributeError):
        zoom.prob = 1.0


def test_compose_chains() -> None:
    torch.manual_seed(0)
    image = torch.randn(1, 8, 8, 8)
    out = Compose([Zoom(prob=0.0), Zoom(prob=0.0)]).apply(image)
    assert torch.equal(out.image, image)


@pytest.mark.parametrize(
    "image",
    [torch.zeros(8, 8, 8), torch.zeros(1, 8, 8, 8, dtype=torch.int32)],
)
def test_invalid_image(image) -> None:
    with pytest.raises((ValueError, TypeError)):
        Zoom().apply(image)


def test_invalid_targets() -> None:
    image = torch.zeros(1, 8, 8, 8)
    with pytest.raises(ValueError):
        Zoom().apply(image, boxes=torch.zeros(2, 4))
    with pytest.raises(ValueError):
        Zoom().apply(image, boxes=torch.zeros(2, 6), labels=torch.zeros(3))
    with pytest.raises(ValueError):
        Zoom().apply(image, masks=torch.zeros(1, 4, 4, 4))


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        Zoom(prob=1.5)
    with pytest.raises(ValueError):
        Zoom(min_zoom=2.0, max_zoom=1.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["float16", "bfloat16"])
@pytest.mark.parametrize("aug", ALL, ids=IDS)
def test_half_precision_is_respected(aug, dtype, sample) -> None:
    """The image keeps its (half precision) dtype and stays finite; masks keep theirs too."""
    current = clone_sample(sample)
    current["image"] = current["image"].to(dtype)
    out = aug.apply(**current)
    assert out.image.dtype == dtype
    assert torch.isfinite(out.image.float()).all()
    assert out.masks.dtype == sample["masks"].dtype
    assert out.boxes.dtype == sample["boxes"].dtype  # targets stay float32 whatever the image dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("aug", ALL, ids=IDS)
def test_targets_may_live_on_another_device(aug) -> None:
    """A GPU image with CPU boxes, labels and masks works and the targets stay on the CPU."""
    torch.manual_seed(0)
    image = torch.randn(2, 12, 14, 16, device="cuda")
    boxes = torch.tensor([[1.0, 1, 1, 6, 6, 6], [5.0, 4, 3, 12, 11, 9]])
    labels = torch.tensor([1, 2])
    masks = torch.zeros(2, 12, 14, 16, dtype=torch.uint8)
    masks[0, 1:6, 1:6, 1:6] = 1
    out = aug.apply(image, boxes, labels, masks)
    assert out.image.device.type == "cuda"
    assert out.boxes.device.type == out.labels.device.type == out.masks.device.type == "cpu"
