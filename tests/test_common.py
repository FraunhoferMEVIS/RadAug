from __future__ import annotations

import pytest
import torch

from radaug import GIN, Compose, GaussianNoise, Pipeline, Zoom
from tests.conftest import always_on

ALL = always_on()
IDS = [f"{type(a).__name__}-{i}" for i, a in enumerate(ALL)]


@pytest.mark.parametrize("aug", ALL, ids=IDS)
def test_contract(aug, sample, device) -> None:
    originals = {k: v.clone() for k, v in sample.items()}
    for _ in range(5):
        out = aug.apply(**sample)
        assert out.image.shape == sample["image"].shape
        assert out.image.dtype == sample["image"].dtype
        assert out.image.device.type == device.type
        assert torch.isfinite(out.image).all()
        n = out.boxes.shape[0]
        assert out.labels.shape[0] == out.masks.shape[0] == n
        assert out.boxes.device.type == device.type
        assert out.masks.dtype == sample["masks"].dtype
        assert out.masks.shape[1:] == sample["image"].shape[1:]
    for key, value in originals.items():
        assert torch.equal(sample[key], value), f"{key} was modified in place"


@pytest.mark.parametrize("aug", ALL, ids=IDS)
def test_optional_targets(aug, sample) -> None:
    out = aug.apply(sample["image"])
    assert out.boxes is None
    assert out.labels is None
    assert out.masks is None
    out = aug.apply(sample["image"], masks=sample["masks"])
    assert out.masks is not None


def test_intensity_leaves_targets_untouched(sample) -> None:
    out = GaussianNoise(prob=1.0).apply(**sample)
    assert out.boxes is sample["boxes"]
    assert out.labels is sample["labels"]
    assert out.masks is sample["masks"]
    assert not torch.equal(out.image, sample["image"])


def test_probability_zero_is_identity(sample) -> None:
    import dataclasses

    for aug in ALL:
        if not hasattr(aug, "prob"):
            continue  # MinBoxExtent and ChannelDropout have no probability
        out = dataclasses.replace(aug, prob=0.0).apply(**sample)
        assert torch.equal(out.image, sample["image"])
        assert torch.equal(out.boxes, sample["boxes"])


def test_seed_reproducibility(sample) -> None:
    pipeline = Pipeline(gin=GIN(prob=1.0))
    torch.manual_seed(123)
    first = pipeline.apply(**sample)
    torch.manual_seed(123)
    second = pipeline.apply(**sample)
    assert torch.equal(first.image, second.image)
    assert torch.equal(first.boxes, second.boxes)


def test_pipeline_keeps_targets_aligned(sample) -> None:
    pipeline = Pipeline(gin=GIN(prob=0.5))
    for seed in range(40):
        torch.manual_seed(seed)
        out = pipeline.apply(**sample)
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
