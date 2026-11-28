"""Command-line runner.

    python -m secfuzzy run config.json --input service=9,food=9
    python -m secfuzzy run config.json --input x=8 --backend ckks
"""
from __future__ import annotations

import argparse

from .backends.plaintext import PlaintextBackend
from .config import build_engine, load_config


def _parse_inputs(text: str):
    inputs = {}
    for pair in text.split(","):
        if not pair.strip():
            continue
        k, v = pair.split("=")
        inputs[k.strip()] = float(v)
    return inputs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="secfuzzy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a FIS config on one input")
    r.add_argument("config", help="path to a JSON/YAML FIS config")
    r.add_argument("--input", required=True, help="comma-separated key=value pairs")
    r.add_argument("--backend", default="plaintext", choices=["plaintext", "ckks"])
    r.add_argument("--degree", type=int, default=None,
                   help="CKKS membership polynomial degree (higher = more accurate, deeper). "
                        "Default: 14 for <=2-antecedent systems (ring 16384), 7 for deeper ones "
                        "(keeps ring 16384); pass 14+ to force the accurate path on ring 32768.")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    backend = PlaintextBackend()
    if args.backend == "ckks":
        from .backends.ckks import CKKSBackend
        max_ant = max((len(r["if"]) for r in config.get("rules", [])), default=2)
        degree = args.degree if args.degree is not None else (14 if max_ant <= 2 else 7)
        backend = CKKSBackend.for_params(degree=degree, max_antecedents=max_ant)
    engine = build_engine(config, backend)
    result = engine.infer(_parse_inputs(args.input))
    print(f"{result:.4f}")
    return result


if __name__ == "__main__":
    main()
