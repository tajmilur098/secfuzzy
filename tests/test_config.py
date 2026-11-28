"""Tests for the JSON config loader: a config-built engine must match code."""
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))

from secfuzzy import PlaintextBackend  # noqa: E402
from secfuzzy.config import build_engine, load_engine, membership_from_spec  # noqa: E402

CFG = os.path.join(HERE, "..", "examples", "configs")


def test_tipping_config_matches_code():
    from examples.tipping import build_engine as code_engine
    code = code_engine(PlaintextBackend())
    cfg = load_engine(os.path.join(CFG, "tipping.json"), PlaintextBackend())
    for s, f in [(2.0, 1.0), (5.0, 5.0), (9.0, 9.0), (3.3, 7.1)]:
        assert cfg.infer({"service": s, "food": f}) == pytest.approx(
            code.infer({"service": s, "food": f}))


def test_clinical_config_matches_code():
    from examples.clinical_risk import build_engine as code_engine
    code = code_engine(PlaintextBackend())
    cfg = load_engine(os.path.join(CFG, "clinical_risk.json"), PlaintextBackend())
    for sy, co in [(1.0, 1.0), (5.0, 3.0), (9.0, 8.0)]:
        assert cfg.infer({"symptom": sy, "comorbidity": co}) == pytest.approx(
            code.infer({"symptom": sy, "comorbidity": co}))


def test_four_input_config_runs():
    eng = load_engine(os.path.join(CFG, "patient_triage.json"), PlaintextBackend())
    pt = {"severity": 9.0, "instability": 8.0, "age_risk": 7.0, "comorbidity": 6.0}
    out = eng.infer(pt)
    assert 0.0 <= out <= 100.0
    # a clearly severe case should score higher than a clearly mild case
    mild = {"severity": 1.0, "instability": 1.0, "age_risk": 2.0, "comorbidity": 1.0}
    assert eng.infer(pt) > eng.infer(mild)


def test_mamdani_config_builds_and_runs():
    config = {
        "type": "mamdani", "tnorm": "min", "resolution": 51,
        "variables": {
            "x": {"lo": {"type": "gaussian", "center": 0, "sigma": 2},
                  "hi": {"type": "gaussian", "center": 10, "sigma": 2}}},
        "output": {"name": "y", "domain": [0, 100],
                   "sets": {"small": {"type": "gaussian", "center": 0, "sigma": 20},
                            "big": {"type": "gaussian", "center": 100, "sigma": 20}}},
        "rules": [{"if": [["x", "lo"]], "then": "small"},
                  {"if": [["x", "hi"]], "then": "big"}],
    }
    eng = build_engine(config, PlaintextBackend())
    out = eng.infer({"x": 8.0})
    assert 0.0 <= out <= 100.0


def test_unknown_membership_type_raises():
    with pytest.raises(ValueError):
        membership_from_spec({"type": "no_such_mf"})
