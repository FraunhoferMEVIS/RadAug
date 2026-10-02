from __future__ import annotations

import pytest
import torch

from radaug import (
    GIN,
    AdditiveBrightness,
    ChannelDropout,
    Contrast,
    Gamma,
    GaussianBlur,
    GaussianNoise,
    LowResolution,
    MultiplicativeBrightness,
)


@pytest.fixture
def image(device) -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(3, 12, 14, 16, device=device) * 2 + 5


def test_noise_synchronization(device) -> None:
    zeros = torch.zeros(2, 8, 8, 8, device=device)
    sync = GaussianNoise(prob=1.0, sigma_range=(0.5, 0.5)).apply(zeros).image
    assert torch.equal(sync[0], sync[1])
    assert sync.std() > 0.3
    per_channel = (
        GaussianNoise(prob=1.0, sigma_range=(0.5, 0.5), synchronize_channels=False)
        .apply(torch.zeros_like(zeros))
        .image
    )
    assert not torch.equal(per_channel[0], per_channel[1])


def test_blur_smooths_and_preserves_mass(device) -> None:
    delta = torch.zeros(1, 15, 15, 15, device=device)
    delta[0, 7, 7, 7] = 1.0
    out = GaussianBlur(prob=1.0, sigma_range=(1.0, 1.0)).apply(delta).image
    assert out.max() < 0.2
    # atol covers cuDNN's default TF32 convolutions on Ampere+ GPUs (~1e-3 relative precision)
    assert torch.isclose(out.sum(), torch.tensor(1.0, device=device), atol=1e-3)


def test_blur_per_channel_sigmas_differ(device) -> None:
    delta = torch.zeros(2, 15, 15, 15, device=device)
    delta[:, 7, 7, 7] = 1.0
    aug = GaussianBlur(prob=1.0, sigma_range=(0.5, 2.0), synchronize_channels=False)
    out = aug.apply(delta).image
    assert not torch.allclose(out[0], out[1])


def test_multiplicative_brightness(image) -> None:
    aug = MultiplicativeBrightness(prob=1.0, multiplier_range=(1.5, 1.5))
    expected = image * 1.5
    assert torch.allclose(aug.apply(image).image, expected)


def test_additive_brightness_is_constant_shift(image) -> None:
    aug = AdditiveBrightness(prob=1.0, mu=2.0, sigma=0.0)
    expected = image + 2.0
    assert torch.allclose(aug.apply(image).image, expected)
    before = image.clone()
    shifted = AdditiveBrightness(prob=1.0, sigma=1.0, synchronize_channels=False).apply(image)
    per_channel = shifted.image - before
    assert per_channel[0].std() < 1e-5
    assert per_channel[0].mean() != per_channel[1].mean()


def test_contrast_preserves_mean_and_scales_std(image) -> None:
    mean, std = image.mean(dim=(1, 2, 3)), image.std(dim=(1, 2, 3))
    out = Contrast(prob=1.0, contrast_range=(2.0, 2.0)).apply(image).image
    assert torch.allclose(out.mean(dim=(1, 2, 3)), mean, atol=1e-4)
    assert torch.allclose(out.std(dim=(1, 2, 3)), 2 * std, rtol=1e-4)


def test_gamma_retains_stats_and_changes_shape(image) -> None:
    original = image.clone()
    aug = Gamma(prob=1.0, gamma_range=(2.0, 2.0), p_invert=0.0, p_retain_stats=1.0)
    out = aug.apply(image).image
    assert torch.allclose(out.mean(dim=(1, 2, 3)), original.mean(dim=(1, 2, 3)), atol=1e-4)
    assert torch.allclose(out.std(dim=(1, 2, 3)), original.std(dim=(1, 2, 3)), atol=1e-4)
    assert not torch.allclose(out, original)


def test_gamma_without_retaining_stats_keeps_range(image) -> None:
    original = image.clone()
    aug = Gamma(prob=1.0, gamma_range=(1.7, 1.7), p_invert=0.0, p_retain_stats=0.0)
    out = aug.apply(image).image
    for c in range(3):
        assert torch.isclose(out[c].min(), original[c].min(), atol=1e-4)
        assert torch.isclose(out[c].max(), original[c].max(), atol=1e-4)
    identity = Gamma(prob=1.0, gamma_range=(1.0, 1.0), p_invert=0.0)
    assert torch.allclose(identity.apply(original.clone()).image, original, atol=1e-4)


def test_low_resolution_constant_image_is_unchanged(device) -> None:
    flat = torch.full((2, 10, 12, 14), 3.0, device=device)
    expected = flat.clone()
    out = LowResolution(prob=1.0, scale_range=(0.3, 0.3)).apply(flat).image
    assert torch.allclose(out, expected)


def test_low_resolution_removes_detail(device) -> None:
    torch.manual_seed(0)
    noise = torch.randn(1, 16, 16, 16, device=device)
    std_before = noise.std()
    out = LowResolution(prob=1.0, scale_range=(0.25, 0.25)).apply(noise).image
    assert out.std() < std_before


@pytest.mark.parametrize("synchronize", [True, False])
def test_gin_preserves_channel_norm(image, synchronize) -> None:
    original = image.clone()
    out = GIN(prob=1.0, synchronize_channels=synchronize).apply(image).image
    norms = original.flatten(1).norm(dim=1)
    assert torch.allclose(out.flatten(1).norm(dim=1), norms, rtol=1e-4)
    assert not torch.allclose(out, original)


def test_gin_channel_synchronization(device) -> None:
    torch.manual_seed(0)
    base = torch.randn(1, 10, 12, 14, device=device)
    same = base.repeat(3, 1, 1, 1)  # three identical channels
    synced = GIN(prob=1.0, synchronize_channels=True).apply(same.clone()).image
    assert torch.allclose(synced[0], synced[1], atol=1e-5)
    assert torch.allclose(synced[0], synced[2], atol=1e-5)
    independent = GIN(prob=1.0, synchronize_channels=False).apply(same.clone()).image
    assert not torch.allclose(independent[0], independent[1], atol=1e-3)
    assert not torch.allclose(independent[0], independent[2], atol=1e-3)


def test_channel_dropout_fill_and_mean(device) -> None:
    image = torch.ones(3, 4, 4, 4, device=device) * torch.tensor(
        [1.0, 2.0, 3.0], device=device
    ).view(3, 1, 1, 1)
    out = ChannelDropout(probabilities=(0.0, 1.0, 0.0), fill_value=-1.0).apply(image).image
    assert (out[1] == -1.0).all()
    assert (out[0] == 1.0).all()
    assert (out[2] == 3.0).all()
    noisy = torch.randn(2, 4, 4, 4, device=device)
    mean = noisy[0].mean()
    out = ChannelDropout(probabilities=(1.0, 0.0), use_mean=True).apply(noisy).image
    assert torch.allclose(out[0], mean.expand_as(out[0]))


def test_channel_dropout_drops_at_most_one(device) -> None:
    aug = ChannelDropout(probabilities=(1.0, 1.0, 1.0))
    for _ in range(20):
        image = torch.ones(3, 4, 4, 4, device=device)
        dropped = (aug.apply(image).image.flatten(1).sum(dim=1) == 0).sum()
        assert dropped == 1


def test_channel_dropout_validation(device) -> None:
    image = torch.ones(2, 4, 4, 4, device=device)
    assert torch.equal(ChannelDropout().apply(image.clone()).image, image)  # disabled
    with pytest.raises(ValueError):
        ChannelDropout(probabilities=(0.5,)).apply(image)
