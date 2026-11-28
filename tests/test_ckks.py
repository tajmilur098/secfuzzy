"""CKKS backend tests. Skipped automatically when TenSEAL is not installed."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ts = pytest.importorskip("tenseal")  # skip the whole module without TenSEAL

from secfuzzy import (  # noqa: E402
    GaussianMF,
    LinguisticVariable,
    PlaintextBackend,
    RuleBase,
    SugenoEngine,
    SugenoRule,
)
from secfuzzy.backends.ckks import CKKSBackend  # noqa: E402


def _build(backend):
    service = LinguisticVariable("service")
    service.add("poor", GaussianMF(0.0, 2.0))
    service.add("good", GaussianMF(5.0, 2.0))
    service.add("excellent", GaussianMF(10.0, 2.0))
    food = LinguisticVariable("food")
    food.add("bad", GaussianMF(0.0, 2.0))
    food.add("great", GaussianMF(10.0, 2.0))
    rules = RuleBase([
        SugenoRule([("service", "poor"), ("food", "bad")], 5.0),
        SugenoRule([("service", "good")], 15.0),
        SugenoRule([("service", "excellent"), ("food", "great")], 25.0),
    ])
    return SugenoEngine({"service": service, "food": food}, rules, backend)


def test_ckks_matches_plaintext_within_tolerance():
    plain = _build(PlaintextBackend())
    enc = _build(CKKSBackend(domain=(0.0, 10.0), degree=6))
    for s, f in [(2.0, 1.0), (5.0, 5.0), (9.0, 9.0)]:
        p = plain.infer({"service": s, "food": f})
        e = enc.infer({"service": s, "food": f})
        # CKKS + polynomial approximation on tip % (0..25 range)
        assert abs(p - e) < 0.5, f"s={s} f={f}: plain={p:.3f} enc={e:.3f}"
