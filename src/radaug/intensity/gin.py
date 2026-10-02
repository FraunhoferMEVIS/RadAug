"""Global Intensity Non-linear (GIN) augmentation with a randomly initialised conv net."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812

from radaug import _random as rnd
from radaug.base import IntensityAugmentation, check_probability


@dataclass(frozen=True)
class GINConfig:
    """Configuration of :class:`GIN`.

    Attributes:
        prob: Probability of applying the augmentation (RadYOLO disables it by default).
        layers: Number of convolution layers (>= 1).
        channels: Width of the hidden layers (>= 1).
        p_kernel_size_one: Probability that a layer uses a 1x1x1 instead of a 3x3x3 kernel.
    """

    prob: float = 0.0
    layers: int = 4
    channels: int = 2
    p_kernel_size_one: float = 0.8

    def __post_init__(self) -> None:
        check_probability("prob", self.prob)
        check_probability("p_kernel_size_one", self.p_kernel_size_one)
        if self.layers < 1 or self.channels < 1:
            msg = f"layers and channels must be >= 1, got {self.layers}, {self.channels}"
            raise ValueError(msg)


class GIN(IntensityAugmentation):
    """Pass every channel through a freshly randomised conv net and blend with the input.

    Weights and biases are drawn from ``N(0, 1)`` on each call. Per channel and layer, a 1x1x1 or
    3x3x3 kernel is picked; leaky ReLU follows every layer but the last. The output is blended with
    the input by a random ``alpha`` and rescaled to the Frobenius norm of the input.
    """

    def __init__(self, config: GINConfig | None = None) -> None:
        self.config = config or GINConfig()
        super().__init__(self.config.prob)

    @torch.no_grad()
    def _transform(self, image: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        dims = [1] + [cfg.channels] * (cfg.layers - 1) + [1]
        dtype, dev = image.dtype, image.device
        # (weight, bias) pairs for the 3x3x3 and the 1x1x1 variant of every layer.
        params = [
            tuple(
                (
                    torch.randn(out, inp, k, k, k, dtype=dtype, device=dev),
                    torch.randn(out, dtype=dtype, device=dev),
                )
                for k in (3, 1)
            )
            for inp, out in itertools.pairwise(dims)
        ]
        for c in range(image.shape[0]):
            source = image[c][None, None]
            x = source
            for i, (conv3, conv1) in enumerate(params):
                weight, bias = conv1 if rnd.chance(cfg.p_kernel_size_one) else conv3
                x = F.conv3d(x, weight, bias, padding=weight.shape[-1] // 2)
                if i < len(params) - 1:
                    x = F.leaky_relu(x)
            alpha = rnd.uniform(0.0, 1.0)
            mixed = alpha * source + (1 - alpha) * x
            mixed = mixed * (
                torch.linalg.vector_norm(source) / (torch.linalg.vector_norm(mixed) + 1e-6)
            )
            image[c] = mixed[0, 0]
        return image
