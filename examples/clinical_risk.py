"""Second worked example: clinical risk scoring as a 0-order Sugeno FIS.

Inputs are symptom severity and comorbidity level, each on a 0-10 scale.
Output is a risk score on 0-100. Like the tipping example, it runs in
plaintext or under CKKS without any change to the model.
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

    symptom = LinguisticVariable("symptom")
    symptom.add("mild", GaussianMF(0.0, 2.5))
    symptom.add("severe", GaussianMF(10.0, 2.5))

    comorbidity = LinguisticVariable("comorbidity")
    comorbidity.add("low", GaussianMF(0.0, 2.5))
    comorbidity.add("high", GaussianMF(10.0, 2.5))

    variables = {"symptom": symptom, "comorbidity": comorbidity}

    rules = RuleBase([
        SugenoRule([("symptom", "mild"), ("comorbidity", "low")], 10.0),
        SugenoRule([("symptom", "severe")], 70.0),
        SugenoRule([("symptom", "severe"), ("comorbidity", "high")], 95.0),
    ])

    return SugenoEngine(variables, rules, backend, tnorm="product")


if __name__ == "__main__":
    engine = build_engine()
    print("Clinical risk scoring (plaintext):")
    for sy, co in [(1.0, 1.0), (5.0, 3.0), (9.0, 8.0)]:
        risk = engine.infer({"symptom": sy, "comorbidity": co})
        print(f"  symptom={sy:>4}, comorbidity={co:>4}  ->  risk = {risk:5.2f}")
