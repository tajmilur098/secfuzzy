"""Reference backend over plain real numbers.

Used for development, correctness tests, and as the fidelity oracle that the
encrypted backends are compared against.
"""
from __future__ import annotations

import math

from .base import Backend


class PlaintextBackend(Backend):
    name = "plaintext"

    def const(self, x: float) -> float:
        return float(x)

    def add(self, a: float, b: float) -> float:
        return a + b

    def mul(self, a: float, b: float) -> float:
        return a * b

    def gaussian(self, x: float, center: float, sigma: float, domain=None) -> float:
        return math.exp(-((x - center) ** 2) / (2.0 * sigma * sigma))

    def sigmoid(self, x: float, slope: float, center: float, domain=None) -> float:
        return 1.0 / (1.0 + math.exp(-slope * (x - center)))

    def maximum(self, a: float, b: float) -> float:
        return max(a, b)

    def minimum(self, a: float, b: float) -> float:
        return min(a, b)

    def reveal(self, a: float) -> float:
        return float(a)
