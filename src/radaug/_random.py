"""Scalar random draws on the global torch RNG.

All parameters are sampled on the CPU so that augmenting a CUDA image never forces a device
sync for the random numbers. Seed with ``torch.manual_seed`` for reproducibility.
"""

from __future__ import annotations

import torch


def chance(p: float) -> bool:
    """Return ``True`` with probability ``p``."""
    return bool(torch.rand(()).item() < p)


def uniform(low: float, high: float) -> float:
    """Draw a float from ``U(low, high)``."""
    return low + (high - low) * float(torch.rand(()).item())


def normal(mean: float, std: float) -> float:
    """Draw a float from ``N(mean, std**2)``."""
    return mean + std * float(torch.randn(()).item())


def randint(low: int, high: int) -> int:
    """Draw an int uniformly from the inclusive range ``[low, high]``."""
    return low + int(torch.randint(0, high - low + 1, ()).item())
