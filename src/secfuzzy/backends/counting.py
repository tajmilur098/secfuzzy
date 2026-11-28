"""A backend wrapper that counts operations.

Wrap any backend to tally how many times each operation runs during an
inference. For Mamdani this reveals the number of secure comparisons
(``minimum`` + ``maximum``) that an encrypted backend would have to perform,
which is the real measure of the Mamdani implementation cost.
"""
from __future__ import annotations

from .base import Backend, Value


class CountingBackend(Backend):
    name = "counting"

    def __init__(self, inner: Backend):
        self.inner = inner
        self.counts = {
            "const": 0, "encrypt": 0, "add": 0, "mul": 0,
            "gaussian": 0, "minimum": 0, "maximum": 0,
        }

    def const(self, x):
        self.counts["const"] += 1
        return self.inner.const(x)

    def encrypt(self, x):
        self.counts["encrypt"] += 1
        return self.inner.encrypt(x)

    def add(self, a, b):
        self.counts["add"] += 1
        return self.inner.add(a, b)

    def mul(self, a, b):
        self.counts["mul"] += 1
        return self.inner.mul(a, b)

    def gaussian(self, x, center, sigma, domain=None):
        self.counts["gaussian"] += 1
        return self.inner.gaussian(x, center, sigma, domain=domain)

    def sigmoid(self, x, slope, center, domain=None):
        self.counts["sigmoid"] = self.counts.get("sigmoid", 0) + 1
        return self.inner.sigmoid(x, slope, center, domain=domain)

    def minimum(self, a, b):
        self.counts["minimum"] += 1
        return self.inner.minimum(a, b)

    def maximum(self, a, b):
        self.counts["maximum"] += 1
        return self.inner.maximum(a, b)

    def reveal(self, a):
        return self.inner.reveal(a)

    @property
    def secure_comparisons(self) -> int:
        """min + max calls: each needs a secure comparison under encryption."""
        return self.counts["minimum"] + self.counts["maximum"]
