from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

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
    Rotation,
    Zoom,
)

if TYPE_CHECKING:
    from radaug.base import Augmentation


def clone_sample(sample: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Deep copy of a sample dict (augmentations work in place)."""
    return {key: value.clone() for key, value in sample.items()}


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
        ),
    ]
)
def device(request: pytest.FixtureRequest) -> torch.device:
    return torch.device(request.param)


@pytest.fixture
def sample(device: torch.device) -> dict[str, torch.Tensor]:
    """A 2-channel (D=24, H=32, W=28) volume with two boxes and matching instance masks."""
    torch.manual_seed(0)
    image = torch.randn(2, 24, 32, 28, device=device)
    boxes = torch.tensor([[4.0, 6, 3, 14, 20, 12], [16, 10, 8, 26, 28, 20]], device=device)
    labels = torch.tensor([1, 2], device=device)
    masks = torch.zeros(2, 24, 32, 28, dtype=torch.uint8, device=device)
    masks[0, 3:12, 6:20, 4:14] = 1
    masks[1, 8:20, 10:28, 16:26] = 1
    return {"image": image, "boxes": boxes, "labels": labels, "masks": masks}


def always_on() -> list[Augmentation]:
    """One instance of every augmentation configured to always fire."""
    return [
        Zoom(prob=1.0),
        Zoom(prob=1.0, uniform=True, padding="random"),
        Rotation(prob=1.0),
        Cutout(prob=1.0),
        Mirror(prob=1.0),
        MinBoxExtent(),
        GaussianNoise(prob=1.0, synchronize_channels=False),
        GaussianBlur(prob=1.0),
        GaussianBlur(prob=1.0, synchronize_channels=False),
        MultiplicativeBrightness(prob=1.0),
        AdditiveBrightness(prob=1.0, synchronize_channels=False),
        Contrast(prob=1.0),
        LowResolution(prob=1.0),
        LowResolution(prob=1.0, synchronize_channels=False),
        Gamma(prob=1.0, p_invert=0.5),
        GIN(prob=1.0),
        GIN(prob=1.0, synchronize_channels=False),
        ChannelDropout(probabilities=(0.5, 0.5)),
    ]
