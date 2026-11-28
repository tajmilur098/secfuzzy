"""Plaintext Mamdani engine tests and secure-cost accounting."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from secfuzzy import GaussianMF, LinguisticVariable, PlaintextBackend  # noqa: E402
from secfuzzy.backends.counting import CountingBackend  # noqa: E402
from secfuzzy.engine import MamdaniEngine  # noqa: E402
from secfuzzy.rules import MamdaniRule  # noqa: E402


def _build(backend, resolution=101):
    service = LinguisticVariable("service")
    service.add("poor", GaussianMF(0.0, 2.0))
    service.add("good", GaussianMF(5.0, 2.0))
    service.add("excellent", GaussianMF(10.0, 2.0))
    food = LinguisticVariable("food")
    food.add("bad", GaussianMF(0.0, 2.0))
    food.add("great", GaussianMF(10.0, 2.0))
    tip = LinguisticVariable("tip")
    tip.add("cheap", GaussianMF(0.0, 4.0))
    tip.add("average", GaussianMF(12.5, 4.0))
    tip.add("generous", GaussianMF(25.0, 4.0))
    rules = [
        MamdaniRule([("service", "poor"), ("food", "bad")], "cheap"),
        MamdaniRule([("service", "good")], "average"),
        MamdaniRule([("service", "excellent"), ("food", "great")], "generous"),
    ]
    return MamdaniEngine({"service": service, "food": food}, tip,
                         (0.0, 25.0), rules, backend, resolution=resolution)


def test_output_within_domain():
    eng = _build(PlaintextBackend())
    for s, f in [(2.0, 1.0), (5.0, 5.0), (9.0, 9.0)]:
        out = eng.infer({"service": s, "food": f})
        assert 0.0 <= out <= 25.0


def test_monotonic_in_service():
    eng = _build(PlaintextBackend())
    outs = [eng.infer({"service": s, "food": s}) for s in [1.0, 3.0, 5.0, 7.0, 9.0]]
    assert all(outs[i] <= outs[i + 1] + 1e-6 for i in range(len(outs) - 1))


def test_secure_comparisons_are_counted():
    counter = CountingBackend(PlaintextBackend())
    eng = _build(counter, resolution=101)
    eng.infer({"service": 9.0, "food": 9.0})
    # Mamdani needs many secure min/max per inference (Sugeno needs zero)
    assert counter.secure_comparisons > 100
