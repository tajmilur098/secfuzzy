"""Independent correctness check.

Recomputes the 0-order Sugeno output with a standalone reference function
that shares no code with the engine, and asserts the engine matches it. This
validates the engine's logic, not just its self-consistency.

An optional cross-check against the external Simpful library is provided as a
script, examples/validate_simpful.py, so a library-API mismatch cannot break
this suite.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from secfuzzy import (  # noqa: E402
    GaussianMF,
    LinguisticVariable,
    PlaintextBackend,
    RuleBase,
    SugenoEngine,
    SugenoRule,
)


def _reference_sugeno(inputs, var_sets, rules, tnorm="product"):
    """Standalone Sugeno reference — no secfuzzy engine code involved."""
    def gaussian(x, c, s):
        return math.exp(-((x - c) ** 2) / (2 * s * s))

    num = 0.0
    den = 0.0
    for antecedents, z in rules:
        degrees = [gaussian(inputs[v], *var_sets[v][s]) for (v, s) in antecedents]
        if tnorm == "product":
            w = 1.0
            for d in degrees:
                w *= d
        else:
            w = min(degrees)
        num += w * z
        den += w
    return num / den


def test_engine_matches_independent_reference():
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
    engine = SugenoEngine({"service": service, "food": food}, rules,
                          PlaintextBackend(), tnorm="product")

    var_sets = {
        "service": {"poor": (0.0, 2.0), "good": (5.0, 2.0), "excellent": (10.0, 2.0)},
        "food": {"bad": (0.0, 2.0), "great": (10.0, 2.0)},
    }
    ref_rules = [
        ([("service", "poor"), ("food", "bad")], 5.0),
        ([("service", "good")], 15.0),
        ([("service", "excellent"), ("food", "great")], 25.0),
    ]
    for s, f in [(2.0, 1.0), (5.0, 5.0), (9.0, 9.0), (3.3, 7.1), (0.0, 10.0)]:
        got = engine.infer({"service": s, "food": f})
        ref = _reference_sugeno({"service": s, "food": f}, var_sets, ref_rules)
        assert abs(got - ref) < 1e-9, f"s={s} f={f}: engine={got} ref={ref}"
