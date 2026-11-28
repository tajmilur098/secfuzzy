"""Seam for the secure-comparison backend (Mamdani / triangular membership).

The CKKS backend (``backends/ckks.py``) covers the linear Sugeno path. This
stub is the remaining piece: secure ``maximum``/``minimum`` via a SWIFT-style
FHE + secret-sharing protocol (TIFS 2025). Implement it on a networked machine
to unlock Mamdani inference and triangular membership.
"""
from __future__ import annotations

from .base import Backend


class SecureCmpBackend(Backend):
    """Secure comparison backend — SWIFT-style secure ReLU / max-pooling."""

    name = "secure-cmp"

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "SecureCmpBackend needs the SWIFT secure ReLU / max-pooling protocol. "
            "Implement maximum()/minimum() here for Mamdani and triangular MFs."
        )

    def const(self, x):  # pragma: no cover - stub
        raise NotImplementedError

    def add(self, a, b):  # pragma: no cover - stub
        raise NotImplementedError

    def mul(self, a, b):  # pragma: no cover - stub
        raise NotImplementedError

    def gaussian(self, x, center, sigma):  # pragma: no cover - stub
        raise NotImplementedError
