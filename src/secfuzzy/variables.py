"""Linguistic variables and membership functions.

Each membership function evaluates itself through the backend, so it works
unchanged in plaintext or encrypted mode. ``GaussianMF`` uses only
``gaussian`` (HE-friendly). ``TriangularMF`` uses ``minimum``/``maximum``,
which require a secure comparison protocol in encrypted mode.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from .backends.base import Backend, Value

Domain = Optional[Tuple[float, float]]


class MembershipFunction:
    def eval(self, backend: Backend, x: Value, domain: Domain = None) -> Value:  # pragma: no cover
        raise NotImplementedError


@dataclass
class GaussianMF(MembershipFunction):
    center: float
    sigma: float

    def eval(self, backend: Backend, x: Value, domain: Domain = None) -> Value:
        return backend.gaussian(x, self.center, self.sigma, domain=domain)


@dataclass
class TriangularMF(MembershipFunction):
    """Triangle a<=b<=c. Needs secure min/max in encrypted mode."""

    a: float
    b: float
    c: float

    def eval(self, backend: Backend, x: Value, domain: Domain = None) -> Value:
        return backend.triangular(x, self.a, self.b, self.c, domain=domain)


@dataclass
class TrapezoidalMF(MembershipFunction):
    """Trapezoid a < b <= c < d. Needs secure min/max in encrypted mode."""

    a: float
    b: float
    c: float
    d: float

    def __post_init__(self):
        if not (self.a < self.b <= self.c < self.d):
            raise ValueError("trapezoid requires a < b <= c < d")

    def eval(self, backend: Backend, x: Value, domain: Domain = None) -> Value:
        return backend.trapezoidal(x, self.a, self.b, self.c, self.d, domain=domain)


@dataclass
class SigmoidMF(MembershipFunction):
    """Logistic sigmoid with the given slope and center."""

    slope: float
    center: float

    def eval(self, backend: Backend, x: Value, domain: Domain = None) -> Value:
        return backend.sigmoid(x, self.slope, self.center, domain=domain)


@dataclass
class LinguisticVariable:
    name: str
    sets: Dict[str, MembershipFunction] = field(default_factory=dict)
    domain: Domain = None

    def add(self, label: str, mf: MembershipFunction) -> "LinguisticVariable":
        self.sets[label] = mf
        return self
