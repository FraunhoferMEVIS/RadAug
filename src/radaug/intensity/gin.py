"""Global Intensity Non-linear (GIN) augmentation with a randomly initialised conv net.

Reference: C. Ouyang et al., "Causality-inspired Single-source Domain Generalization for Medical
Image Segmentation", IEEE Transactions on Medical Imaging 42(4), 2023,
https://doi.org/10.1109/TMI.2022.3224067 (preprint: https://arxiv.org/abs/2111.12525).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812

from radaug import _random as rnd
from radaug.base import IntensityAugmentation, check_probability

_Net = tuple[list[tuple[torch.Tensor, torch.Tensor]], float]  # ((weight, bias) per layer, alpha)


@dataclass(frozen=True, kw_only=True)
class GIN(IntensityAugmentation):
    """Pass the image through a freshly randomised conv net and blend with the input (in place).

    This is the global intensity non-linear augmentation of Ouyang et al. (see the module
    docstring for the reference).

    Weights and biases are drawn from ``N(0, 1)`` on each call. Per layer, a 1x1x1 or 3x3x3 kernel
    is picked; leaky ReLU follows every layer but the last. The output is blended with the input by
    a random ``alpha`` and each channel is rescaled to the Frobenius norm of the input channel.
    The network is applied channel by channel and the result is written back into the image, so
    the temporary memory is that of one channel (times the hidden width).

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
        shared = self._draw_net(image) if self.synchronize_channels else None
        for c in range(image.shape[0]):
            _apply_net(shared or self._draw_net(image), image[c])
        return image

    def _draw_net(self, like: torch.Tensor) -> _Net:
        """Draw the random weights, kernel sizes and blend factor ``alpha`` of one network."""
        dims = [1] + [self.channels] * (self.layers - 1) + [1]
        layers = []
        for n_in, n_out in itertools.pairwise(dims):
            k = 1 if rnd.chance(self.p_kernel_size_one) else 3
            weight = torch.randn(n_out, n_in, k, k, k, dtype=like.dtype, device=like.device)
            bias = torch.randn(n_out, dtype=like.dtype, device=like.device)
            layers.append((weight, bias))
        return layers, rnd.uniform(0.0, 1.0)


def _apply_net(net: _Net, channel: torch.Tensor) -> None:
    """Replace the channel ``(D, H, W)`` by the blended, norm-preserving network output.

    Activations are ``(channels, voxels)`` matrices. A 1x1x1 layer is a matrix product, which is
    much faster than ``conv3d`` for the very small channel counts used here.
    """
    layers, alpha = net
    shape = channel.shape
    source = channel.reshape(1, -1)
    out = source
    for i, (weight, bias) in enumerate(layers):
        n_out, n_in, k = weight.shape[:3]
        if k == 1:
            out = torch.addmm(bias[:, None], weight.view(n_out, n_in), out)
        else:
            out = F.conv3d(out.view(1, n_in, *shape), weight, bias, padding=1).view(n_out, -1)
        if i < len(layers) - 1:
            out = F.leaky_relu_(out)  # in place on the fresh layer output
    # Frobenius norms accumulate in float32: in half precision they overflow above 65504.
    norm_in = torch.linalg.vector_norm(source, dtype=torch.float32)
    out.mul_(1 - alpha).add_(source, alpha=alpha)  # alpha * input + (1 - alpha) * network
    scale = norm_in / (torch.linalg.vector_norm(out, dtype=torch.float32) + 1e-6)
    torch.mul(out.view(shape), scale, out=channel)
