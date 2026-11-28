"""Load a fuzzy inference system from a JSON (or YAML) configuration file.

This lets a user define a complete fuzzy system in a data file and run it
without writing Python. JSON needs no dependencies; YAML is supported when
PyYAML is installed.

Sugeno schema::

    {
      "type": "sugeno",
      "tnorm": "product",
      "variables": {
        "service": {
          "poor": {"type": "gaussian", "center": 0, "sigma": 2},
          "good": {"type": "gaussian", "center": 5, "sigma": 2}
        }
      },
      "rules": [
        {"if": [["service", "poor"], ["food", "bad"]], "then": 5.0}
      ]
    }

Mamdani schema additionally needs an output variable and domain, and each
rule's ``then`` is an output set label::

    {
      "type": "mamdani", "tnorm": "min", "resolution": 101,
      "variables": {...},
      "output": {"name": "tip", "domain": [0, 25],
                 "sets": {"cheap": {"type": "gaussian", "center": 0, "sigma": 4}}},
      "rules": [{"if": [["service", "poor"]], "then": "cheap"}]
    }
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

from .backends.base import Backend
from .backends.plaintext import PlaintextBackend
from .engine import MamdaniEngine, SugenoEngine
from .rules import MamdaniRule, RuleBase, SugenoRule
from .variables import (GaussianMF, LinguisticVariable, SigmoidMF,
                        TrapezoidalMF, TriangularMF)


def membership_from_spec(spec: Dict[str, Any]):
    """Build a membership function from a {"type": ..., ...} dict."""
    t = str(spec.get("type", "gaussian")).lower()
    if t == "gaussian":
        return GaussianMF(float(spec["center"]), float(spec["sigma"]))
    if t == "triangular":
        return TriangularMF(float(spec["a"]), float(spec["b"]), float(spec["c"]))
    if t == "trapezoidal":
        return TrapezoidalMF(float(spec["a"]), float(spec["b"]),
                             float(spec["c"]), float(spec["d"]))
    if t == "sigmoid":
        return SigmoidMF(float(spec["slope"]), float(spec["center"]))
    raise ValueError(f"unknown membership function type: {t!r}")


def _build_variables(var_specs: Dict[str, Any],
                     domains: Dict[str, Any] = None) -> Dict[str, LinguisticVariable]:
    domains = domains or {}
    variables = {}
    for name, sets in var_specs.items():
        v = LinguisticVariable(name)
        dom = domains.get(name)
        if dom is not None:
            v.domain = (float(dom[0]), float(dom[1]))
        for label, spec in sets.items():
            v.add(label, membership_from_spec(spec))
        variables[name] = v
    return variables


def load_config(path: str) -> dict:
    """Read a JSON or YAML config file into a dict."""
    if path.lower().endswith((".yaml", ".yml")):
        try:
            import yaml  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise ImportError("YAML config needs PyYAML: pip install pyyaml") from exc
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_engine(config: dict, backend: Optional[Backend] = None):
    """Construct a SugenoEngine or MamdaniEngine from a config dict."""
    backend = backend or PlaintextBackend()
    kind = str(config.get("type", "sugeno")).lower()
    variables = _build_variables(config["variables"], config.get("input_domains"))

    if kind == "sugeno":
        tnorm = config.get("tnorm", "product")
        rules = RuleBase([
            SugenoRule([tuple(a) for a in r["if"]], float(r["then"]))
            for r in config["rules"]
        ])
        return SugenoEngine(variables, rules, backend, tnorm=tnorm)

    if kind == "mamdani":
        tnorm = config.get("tnorm", "min")
        out = config["output"]
        output_var = LinguisticVariable(out.get("name", "output"))
        for label, spec in out["sets"].items():
            output_var.add(label, membership_from_spec(spec))
        rules = [MamdaniRule([tuple(a) for a in r["if"]], r["then"]) for r in config["rules"]]
        domain = tuple(out["domain"])
        resolution = int(config.get("resolution", 101))
        return MamdaniEngine(variables, output_var, domain, rules, backend,
                             tnorm=tnorm, resolution=resolution)

    raise ValueError(f"unknown FIS type: {kind!r}")


def load_engine(path: str, backend: Optional[Backend] = None):
    """Load a config file and build its engine in one step."""
    return build_engine(load_config(path), backend)
