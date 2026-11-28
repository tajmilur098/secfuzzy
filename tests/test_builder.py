"""Tests for the builder model layer and the non-Gaussian sample."""
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))

from secfuzzy import PlaintextBackend  # noqa: E402
from secfuzzy.builder import (config_from_model, encryptable, model_from_config,  # noqa: E402
                              new_model, uses_piecewise_membership)
from secfuzzy.config import build_engine, load_engine  # noqa: E402

CFG = os.path.join(HERE, "..", "examples", "configs")


def test_model_config_roundtrip():
    import json
    cfg = json.load(open(os.path.join(CFG, "patient_triage.json")))
    model = model_from_config(cfg)
    back = config_from_model(model)
    # same structure and values survive the round trip
    assert back["type"] == cfg["type"]
    assert set(back["variables"]) == set(cfg["variables"])
    assert len(back["rules"]) == len(cfg["rules"])
    # a config built from the round-tripped version runs identically
    e1 = build_engine(cfg, PlaintextBackend())
    e2 = build_engine(back, PlaintextBackend())
    pt = {"severity": 7.0, "instability": 6.0, "age_risk": 5.0, "comorbidity": 4.0}
    assert e1.infer(pt) == pytest.approx(e2.infer(pt))


def test_new_model_builds_and_runs():
    eng = build_engine(config_from_model(new_model()), PlaintextBackend())
    assert 0.0 <= eng.infer({"x": 5.0}) <= 100.0


def test_comfort_config_runs_plaintext():
    eng = load_engine(os.path.join(CFG, "comfort.json"), PlaintextBackend())
    out = eng.infer({"temperature": 5.0, "humidity": 2.0})  # warm & low -> high comfort
    assert 0.0 <= out <= 100.0


def test_piecewise_detection_and_encryptable():
    import json
    comfort = json.load(open(os.path.join(CFG, "comfort.json")))
    tipping = json.load(open(os.path.join(CFG, "tipping.json")))
    assert uses_piecewise_membership(comfort) is True      # triangular/trapezoidal
    assert uses_piecewise_membership(tipping) is False     # all gaussian
    # both are product-t-norm Sugeno, so both are encryptable (poly approx)
    assert encryptable(comfort) is True
    assert encryptable(tipping) is True
    assert encryptable({"type": "sugeno", "tnorm": "min"}) is False
    assert encryptable({"type": "mamdani", "tnorm": "min"}) is False
