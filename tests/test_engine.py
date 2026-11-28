"""Correctness tests for the plaintext Sugeno engine.

These validate the engine's aggregation logic against the Sugeno definition
computed independently, plus structural properties (single-rule identity,
bounds, backend seam for non-linear ops).
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from secfuzzy import (  # noqa: E402
    GaussianMF,
    LinguisticVariable,
    PlaintextBackend,
    RuleBase,
    SugenoEngine,
    SugenoRule,
    TriangularMF,
)
from secfuzzy.backends.base import Backend  # noqa: E402


def gauss(x, c, s):
    return math.exp(-((x - c) ** 2) / (2 * s * s))


def simple_engine(tnorm="product"):
    v = LinguisticVariable("x")
    v.add("lo", GaussianMF(0.0, 2.0))
    v.add("hi", GaussianMF(10.0, 2.0))
    rules = RuleBase([
        SugenoRule([("x", "lo")], 0.0),
        SugenoRule([("x", "hi")], 100.0),
    ])
    return SugenoEngine({"x": v}, rules, PlaintextBackend(), tnorm=tnorm)


def test_single_rule_returns_its_consequent():
    v = LinguisticVariable("x").add("any", GaussianMF(5.0, 3.0))
    eng = SugenoEngine({"x": v}, RuleBase([SugenoRule([("x", "any")], 42.0)]),
                       PlaintextBackend())
    # one rule: weighted average = consequent regardless of firing strength
    assert eng.infer({"x": 1.0}) == pytest.approx(42.0)
    assert eng.infer({"x": 7.3}) == pytest.approx(42.0)


def test_matches_manual_sugeno_formula():
    eng = simple_engine()
    x = 3.0
    w_lo = gauss(x, 0.0, 2.0)
    w_hi = gauss(x, 10.0, 2.0)
    expected = (w_lo * 0.0 + w_hi * 100.0) / (w_lo + w_hi)
    assert eng.infer({"x": x}) == pytest.approx(expected)


def test_output_within_consequent_bounds():
    eng = simple_engine()
    for x in [0.0, 2.5, 5.0, 7.5, 10.0]:
        out = eng.infer({"x": x})
        assert 0.0 - 1e-9 <= out <= 100.0 + 1e-9


def test_monotonic_in_input():
    eng = simple_engine()
    xs = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    outs = [eng.infer({"x": x}) for x in xs]
    assert all(outs[i] <= outs[i + 1] + 1e-9 for i in range(len(outs) - 1))


def test_product_vs_min_tnorm_differ():
    v = LinguisticVariable("a").add("s", GaussianMF(0.0, 2.0))
    w = LinguisticVariable("b").add("s", GaussianMF(0.0, 2.0))
    rb = RuleBase([SugenoRule([("a", "s"), ("b", "s")], 1.0),
                   SugenoRule([("a", "s")], 0.0)])
    vars_ = {"a": v, "b": w}
    prod = SugenoEngine(vars_, rb, PlaintextBackend(), tnorm="product")
    mn = SugenoEngine(vars_, rb, PlaintextBackend(), tnorm="min")
    # with two antecedents, product <= min, so firing strengths differ
    assert prod.infer({"a": 1.0, "b": 2.0}) != pytest.approx(
        mn.infer({"a": 1.0, "b": 2.0})
    )


def test_zero_denominator_raises():
    v = LinguisticVariable("x").add("far", GaussianMF(1000.0, 0.1))
    eng = SugenoEngine({"x": v}, RuleBase([SugenoRule([("x", "far")], 1.0)]),
                       PlaintextBackend())
    with pytest.raises(ZeroDivisionError):
        eng.infer({"x": 0.0})


def test_triangular_needs_secure_compare_on_abstract_backend():
    # A backend without secure min/max must refuse triangular membership,
    # documenting exactly where SWIFT primitives are required.
    class LinearOnly(Backend):
        name = "linear-only"

        def const(self, x):
            return float(x)

        def add(self, a, b):
            return a + b

        def mul(self, a, b):
            return a * b

        def gaussian(self, x, c, s):
            return 1.0

    tri = TriangularMF(0.0, 5.0, 10.0)
    with pytest.raises(NotImplementedError):
        tri.eval(LinearOnly(), 3.0)


def test_triangular_works_on_plaintext():
    tri = TriangularMF(0.0, 5.0, 10.0)
    b = PlaintextBackend()
    assert tri.eval(b, 5.0) == pytest.approx(1.0)
    assert tri.eval(b, 0.0) == pytest.approx(0.0)
    assert tri.eval(b, 2.5) == pytest.approx(0.5)
