"""Abstract crypto backend.

The fuzzy engine is written only in terms of these operations. The same engine
runs in plaintext (reference and tests) or, once a backend is supplied, over
homomorphically encrypted / secret-shared values on a networked machine.

Linear ops (``const``, ``add``, ``mul``, ``gaussian`` via polynomial) are
HE-friendly. Non-linear ops (``maximum``, ``minimum``) need a secure
comparison protocol such as SWIFT's ReLU / max-pooling (TIFS 2025); backends
that cannot do them raise ``NotImplementedError`` so the engine fails loudly
rather than silently leaking.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

Value = Any  # a plaintext float, or an opaque ciphertext / secret share


class Backend(ABC):
    name = "abstract"

    @abstractmethod
    def const(self, x: float) -> Value:
        """Lift a public constant into the backend domain."""

    def encrypt(self, x: float) -> Value:
        """Lift a *private* client input into the backend domain.

        Plaintext backends treat this like ``const``. Encrypted backends
        override it to produce a ciphertext / secret share.
        """
        return self.const(x)

    @abstractmethod
    def add(self, a: Value, b: Value) -> Value:
        ...

    @abstractmethod
    def mul(self, a: Value, b: Value) -> Value:
        ...

    @abstractmethod
    def gaussian(self, x: Value, center: float, sigma: float, domain=None) -> Value:
        """Gaussian membership. HE backends approximate this with a polynomial.

        ``domain`` is the ``(lo, hi)`` range of the variable this membership
        belongs to. HE backends use it to rescale the input into a
        well-conditioned fitting window; backends that don't approximate
        (plaintext) ignore it.
        """

    def sigmoid(self, x: Value, slope: float, center: float, domain=None) -> Value:
        """Sigmoid membership. HE backends approximate it with a polynomial."""
        raise NotImplementedError(f"{self.name}: sigmoid not implemented")

    # Piecewise-linear membership. The default builds them from min/max, so any
    # backend with secure min/max gets them exactly. HE backends override these
    # with a polynomial approximation (no secure comparison needed).
    def triangular(self, x: Value, a: float, b: float, c: float, domain=None) -> Value:
        up = self.mul(self.add(x, self.const(-a)), self.const(1.0 / (b - a)))
        down = self.mul(self.add(self.const(c), self.mul(x, self.const(-1.0))),
                        self.const(1.0 / (c - b)))
        return self.maximum(self.minimum(up, down), self.const(0.0))

    def trapezoidal(self, x: Value, a: float, b: float, c: float, d: float, domain=None) -> Value:
        up = self.mul(self.add(x, self.const(-a)), self.const(1.0 / (b - a)))
        down = self.mul(self.add(self.const(d), self.mul(x, self.const(-1.0))),
                        self.const(1.0 / (d - c)))
        inner = self.minimum(self.minimum(up, down), self.const(1.0))
        return self.maximum(inner, self.const(0.0))

    # --- non-linear: require a secure comparison protocol ---------------
    def maximum(self, a: Value, b: Value) -> Value:
        raise NotImplementedError(
            f"{self.name}: maximum needs a secure max protocol (e.g. SWIFT max-pool)"
        )

    def minimum(self, a: Value, b: Value) -> Value:
        raise NotImplementedError(
            f"{self.name}: minimum needs a secure compare protocol (e.g. SWIFT ReLU)"
        )

    def reveal(self, a: Value) -> float:
        """Return the plaintext value (client-side decrypt / reconstruct)."""
        raise NotImplementedError(f"{self.name}: reveal not implemented")
