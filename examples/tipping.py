"""Classic tipping problem as a 0-order Takagi-Sugeno system.

Inputs: service and food quality on 0..10.
Output: tip percentage. Three crisp consequents (low/medium/high).
Runs on the plaintext backend; swap in a CKKS backend to run it encrypted.
"""
import os, sys
_r = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [p for p in (_r, os.path.join(_r, "src")) if p not in sys.path]

from secfuzzy import (
    GaussianMF,
    LinguisticVariable,
    PlaintextBackend,
    RuleBase,
    SugenoEngine,
    SugenoRule,
)


def build_engine(backend=None):
    backend = backend or PlaintextBackend()

    service = LinguisticVariable("service")
    service.add("poor", GaussianMF(center=0.0, sigma=2.0))
    service.add("good", GaussianMF(center=5.0, sigma=2.0))
    service.add("excellent", GaussianMF(center=10.0, sigma=2.0))

    food = LinguisticVariable("food")
    food.add("bad", GaussianMF(center=0.0, sigma=2.0))
    food.add("great", GaussianMF(center=10.0, sigma=2.0))

    variables = {"service": service, "food": food}

    rules = RuleBase([
        SugenoRule([("service", "poor"), ("food", "bad")], consequent=5.0),
        SugenoRule([("service", "good")], consequent=15.0),
        SugenoRule([("service", "excellent"), ("food", "great")], consequent=25.0),
    ])

    return SugenoEngine(variables, rules, backend, tnorm="product")


if __name__ == "__main__":
    engine = build_engine()
    for s, f in [(2.0, 1.0), (5.0, 5.0), (9.0, 9.0)]:
        tip = engine.infer({"service": s, "food": f})
        print(f"service={s:>4}, food={f:>4}  ->  tip = {tip:5.2f}%")
