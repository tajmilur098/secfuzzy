"""Pure data-model helpers for the interactive FIS builder in the UI.

The builder keeps a mutable 'model' with a stable integer id on each element,
so UI widgets can key on ids across add/remove. These functions convert between
that model and the plain config schema used by ``secfuzzy.config`` — and are
free of any UI dependency, so they can be unit-tested directly.
"""
from __future__ import annotations

import itertools
from typing import Dict

MF_TYPES = ["gaussian", "triangular", "trapezoidal", "sigmoid"]
# All membership types run on the CKKS path via polynomial approximation.
# Triangular/trapezoidal are piecewise-linear, so their approximation is less
# accurate near the corners (reported in the fidelity figures).
PIECEWISE_MF = {"triangular", "trapezoidal"}

_DEFAULT_PARAMS = {
    "gaussian": {"center": 5.0, "sigma": 2.0},
    "triangular": {"a": 0.0, "b": 5.0, "c": 10.0},
    "trapezoidal": {"a": 0.0, "b": 3.0, "c": 7.0, "d": 10.0},
    "sigmoid": {"slope": 1.0, "center": 5.0},
}


def default_params(mf_type: str) -> Dict[str, float]:
    return dict(_DEFAULT_PARAMS.get(mf_type, _DEFAULT_PARAMS["gaussian"]))


def next_id(model) -> int:
    i = model.get("_next_id", 1000)
    model["_next_id"] = i + 1
    return i


def new_model() -> dict:
    """A minimal starter model: one input, two sets, two rules."""
    m = {"type": "sugeno", "tnorm": "product", "_next_id": 1,
         "variables": [], "rules": []}
    v = {"_id": next_id(m), "name": "x", "domain": [0.0, 10.0], "sets": [
        {"_id": next_id(m), "label": "low", "type": "gaussian", "params": {"center": 0.0, "sigma": 2.0}},
        {"_id": next_id(m), "label": "high", "type": "gaussian", "params": {"center": 10.0, "sigma": 2.0}},
    ]}
    m["variables"].append(v)
    m["rules"] = [
        {"_id": next_id(m), "antecedents": [{"_id": next_id(m), "var": "x", "set": "low"}], "then": 0.0},
        {"_id": next_id(m), "antecedents": [{"_id": next_id(m), "var": "x", "set": "high"}], "then": 100.0},
    ]
    return m


def config_from_model(model) -> dict:
    """Convert a builder model to the config schema used by secfuzzy.config."""
    variables, input_domains = {}, {}
    for v in model["variables"]:
        input_domains[v["name"]] = list(v.get("domain", [0.0, 10.0]))
        sets = {}
        for s in v["sets"]:
            spec = {"type": s["type"]}
            spec.update(s.get("params", {}))
            sets[s["label"]] = spec
        variables[v["name"]] = sets
    rules = [{"if": [[a["var"], a["set"]] for a in r["antecedents"]], "then": r["then"]}
             for r in model["rules"]]
    return {"type": model.get("type", "sugeno"), "tnorm": model.get("tnorm", "product"),
            "input_domains": input_domains, "variables": variables, "rules": rules}


def model_from_config(config) -> dict:
    """Convert a config dict into a builder model, assigning stable ids."""
    counter = itertools.count(1)
    model = {"type": config.get("type", "sugeno"), "tnorm": config.get("tnorm", "product"),
             "variables": [], "rules": []}
    domains = config.get("input_domains", {})
    for name, sets in config.get("variables", {}).items():
        v = {"_id": next(counter), "name": name,
             "domain": list(domains.get(name, [0.0, 10.0])), "sets": []}
        for label, spec in sets.items():
            spec = dict(spec)
            t = spec.pop("type", "gaussian")
            v["sets"].append({"_id": next(counter), "label": label, "type": t, "params": spec})
        model["variables"].append(v)
    for r in config.get("rules", []):
        ants = [{"_id": next(counter), "var": a[0], "set": a[1]} for a in r.get("if", [])]
        model["rules"].append({"_id": next(counter), "antecedents": ants, "then": r.get("then", 0.0)})
    model["_next_id"] = next(counter) + 1000
    return model


def uses_piecewise_membership(config) -> bool:
    """True if any membership function is piecewise-linear (triangular/trapezoidal).

    These still run encrypted (via polynomial approximation) but are less
    accurate near their corners.
    """
    for sets in config.get("variables", {}).values():
        for spec in sets.values():
            if str(spec.get("type", "gaussian")).lower() in PIECEWISE_MF:
                return True
    return False


def encryptable(config) -> bool:
    """True if the CKKS path can run this system.

    Needs a zero-order Sugeno system with the product t-norm. The product
    t-norm and all membership types are polynomial/multiplicative (no secure
    comparison); the min t-norm and Mamdani aggregation need secure min/max.
    """
    return (str(config.get("type", "sugeno")).lower() == "sugeno"
            and str(config.get("tnorm", "product")).lower() == "product")
