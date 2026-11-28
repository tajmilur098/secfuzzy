"""Optional cross-check against the external Simpful library.

Run manually:  pip install simpful  &&  PYTHONPATH=. python examples/validate_simpful.py

This is a script, not a test, so a Simpful API change cannot break the suite.
It builds the same 0-order Sugeno tipping system in both SecFuzzy and Simpful
and prints the two outputs side by side for comparison.
"""
import os, sys
_r = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [p for p in (_r, os.path.join(_r, "src")) if p not in sys.path]

try:
    from simpful import FuzzySystem, FuzzySet, Gaussian_MF, LinguisticVariable as SimpfulLV
except Exception as exc:  # noqa: BLE001
    raise SystemExit(f"Simpful not available ({exc}). Install with: pip install simpful")

from examples.tipping import build_engine


def build_simpful():
    FS = FuzzySystem(show_banner=False)
    FS.add_linguistic_variable("service", SimpfulLV([
        FuzzySet(function=Gaussian_MF(0, 2), term="poor"),
        FuzzySet(function=Gaussian_MF(5, 2), term="good"),
        FuzzySet(function=Gaussian_MF(10, 2), term="excellent"),
    ], universe_of_discourse=[0, 10]))
    FS.add_linguistic_variable("food", SimpfulLV([
        FuzzySet(function=Gaussian_MF(0, 2), term="bad"),
        FuzzySet(function=Gaussian_MF(10, 2), term="great"),
    ], universe_of_discourse=[0, 10]))
    FS.set_crisp_output_value("low", 5)
    FS.set_crisp_output_value("mid", 15)
    FS.set_crisp_output_value("high", 25)
    FS.add_rules([
        "IF (service IS poor) AND (food IS bad) THEN (tip IS low)",
        "IF (service IS good) THEN (tip IS mid)",
        "IF (service IS excellent) AND (food IS great) THEN (tip IS high)",
    ])
    return FS


if __name__ == "__main__":
    ours = build_engine()
    fs = build_simpful()
    print(f"{'service':>8} {'food':>6} {'secfuzzy':>10} {'simpful':>10} {'diff':>8}")
    for s, f in [(2.0, 1.0), (5.0, 5.0), (9.0, 9.0)]:
        a = ours.infer({"service": s, "food": f})
        fs.set_variable("service", s)
        fs.set_variable("food", f)
        b = fs.Sugeno_inference(["tip"])["tip"]
        print(f"{s:>8.1f} {f:>6.1f} {a:>10.3f} {b:>10.3f} {abs(a - b):>8.4f}")
