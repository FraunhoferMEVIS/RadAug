"""Global Intensity Non-linear (GIN) augmentation with a randomly initialised conv net."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812

from radaug import _random as rnd
from radaug.base import IntensityAugmentation, check_probability


@dataclass(frozen=True, kw_only=True)
class GIN(IntensityAugmentation):
    """Pass the image through a freshly randomised conv net and blend with the input.

    Weights and biases are drawn from ``N(0, 1)`` on each call. Per layer, a 1x1x1 or 3x3x3 kernel
    is picked; leaky ReLU follows every layer but the last. The output is blended with the input by
    a random ``alpha`` and each channel is rescaled to the Frobenius norm of the input channel.

    Attributes:
        prob: Probability of applying the augmentation (disabled by default).
        layers: Number of convolution layers (>= 1).
        channels: Width of the hidden layers (>= 1).
        p_kernel_size_one: Probability that a layer uses a 1x1x1 instead of a 3x3x3 kernel.
        synchronize_channels: Apply the same random network (weights, kernel sizes) and the same
            ``alpha`` to all channels (``True``), or draw an independent network and ``alpha`` for
            every channel (``False``).
    """

    prob: float = 0.0
    layers: int = 4
    channels: int = 2
    p_kernel_size_one: float = 0.8
    synchronize_channels: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        check_probability("p_kernel_size_one", self.p_kernel_size_one)
        if self.layers < 1 or self.channels < 1:
            msg = f"layers and channels must be >= 1, got {self.layers}, {self.channels}"
            raise ValueError(msg)

    @torch.no_grad()
    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        if self.synchronize_channels:
            return self._random_net(image[:, None])[:, 0]
        for c in range(image.shape[0]):
            image[c] = self._random_net(image[c][None, None])[0, 0]
        return image

    def _random_net(self, x: torch.Tensor) -> torch.Tensor:
        """Run one freshly drawn network on ``x`` ``(B, 1, D, H, W)`` (all of ``B`` share it)."""
        dims = [1] + [self.channels] * (self.layers - 1) + [1]
        out = x
        for i, (n_in, n_out) in enumerate(itertools.pairwise(dims)):
            k = 1 if rnd.chance(self.p_kernel_size_one) else 3
            weight = torch.randn(n_out, n_in, k, k, k, dtype=x.dtype, device=x.device)
            bias = torch.randn(n_out, dtype=x.dtype, device=x.device)
            out = F.conv3d(out, weight, bias, padding=k // 2)
            if i < self.layers - 1:
                out = F.leaky_relu(out)
        alpha = rnd.uniform(0.0, 1.0)
        mixed = alpha * x + (1 - alpha) * out
        dims_all = (1, 2, 3, 4)
        scale = torch.linalg.vector_norm(x, dim=dims_all, keepdim=True) / (
            torch.linalg.vector_norm(mixed, dim=dims_all, keepdim=True) + 1e-6
        )
        return mixed * scale
