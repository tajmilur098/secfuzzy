"""Mamdani tipping system on the plaintext backend, with a secure-cost count.

Runs Mamdani inference directly (plaintext), then re-runs it through a
counting backend to report how many secure comparisons (min + max) an
encrypted Mamdani backend would need per inference.
"""
import os, sys
_r = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [p for p in (_r, os.path.join(_r, "src")) if p not in sys.path]

from secfuzzy import GaussianMF, LinguisticVariable, PlaintextBackend
from secfuzzy.backends.counting import CountingBackend
from secfuzzy.engine import MamdaniEngine
from secfuzzy.rules import MamdaniRule


def build(backend, resolution=101):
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
                         (0.0, 25.0), rules, backend, tnorm="min", resolution=resolution)


if __name__ == "__main__":
    eng = build(PlaintextBackend())
    print("Mamdani tipping (plaintext):")
    for s, f in [(2.0, 1.0), (5.0, 5.0), (9.0, 9.0)]:
        print(f"  service={s:>4}, food={f:>4}  ->  tip = {eng.infer({'service': s, 'food': f}):5.2f}")

    counter = CountingBackend(PlaintextBackend())
    ceng = build(counter, resolution=101)
    ceng.infer({"service": 9.0, "food": 9.0})
    print("\nPer-inference operation counts (resolution=101, 3 rules):")
    for k, v in counter.counts.items():
        print(f"  {k:>9}: {v}")
    print(f"  secure comparisons needed (min+max): {counter.secure_comparisons}")
