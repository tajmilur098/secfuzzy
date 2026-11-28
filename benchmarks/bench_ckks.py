"""CKKS benchmark: per-stage latency, ciphertext sizes, and fidelity.

Requires TenSEAL.

    PYTHONPATH=.  python benchmarks/bench_ckks.py
    PYTHONPATH=.  python benchmarks/bench_ckks.py --rules 2 4 8 16 --repeats 5 --csv bench.csv

Stages measured per inference:
  * encrypt   - client encrypts its input vector
  * inference - server evaluates the rule base on ciphertexts (aggregate)
  * decrypt   - client reveals numerator and denominator
Sizes: serialized bytes of one encrypted input and of the output numerator.
Fidelity: |plaintext - encrypted| on the crisp output.
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time

_r = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [p for p in (_r, os.path.join(_r, "src")) if p not in sys.path]

from secfuzzy import (  # noqa: E402
    GaussianMF,
    LinguisticVariable,
    PlaintextBackend,
    RuleBase,
    SugenoEngine,
    SugenoRule,
)
from secfuzzy.backends.ckks import CKKSBackend  # noqa: E402


def build_fis(n_rules: int, n_vars: int = 2, domain=(0.0, 10.0)):
    """Synthetic FIS: n_vars inputs, 3 Gaussian sets each, n_rules rules."""
    lo, hi = domain
    sigma = (hi - lo) / 5.0
    variables = {}
    for vi in range(n_vars):
        name = f"x{vi}"
        v = LinguisticVariable(name)
        v.add("lo", GaussianMF(lo, sigma))
        v.add("mid", GaussianMF((lo + hi) / 2.0, sigma))
        v.add("hi", GaussianMF(hi, sigma))
        variables[name] = v
    labels = ["lo", "mid", "hi"]
    rules = []
    for r in range(n_rules):
        ants = [(f"x{vi}", labels[(r + vi) % 3]) for vi in range(n_vars)]
        z = (r / max(1, n_rules - 1)) * 100.0
        rules.append(SugenoRule(ants, z))
    return variables, RuleBase(rules)


def _stats(samples):
    return statistics.mean(samples), (statistics.pstdev(samples) if len(samples) > 1 else 0.0)


def bench_one(backend, variables, rulebase, inputs, repeats):
    eng = SugenoEngine(variables, rulebase, backend)

    enc_t, inf_t, dec_t = [], [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        lifted = {k: backend.encrypt(v) for k, v in inputs.items()}
        t1 = time.perf_counter()
        num, den = eng.aggregate(lifted)
        t2 = time.perf_counter()
        _ = backend.reveal(num) / backend.reveal(den)
        t3 = time.perf_counter()
        enc_t.append(t1 - t0)
        inf_t.append(t2 - t1)
        dec_t.append(t3 - t2)

    in_bytes = len(backend.encrypt(next(iter(inputs.values()))).serialize())
    num, den = eng.aggregate({k: backend.encrypt(v) for k, v in inputs.items()})
    out_bytes = len(num.serialize())
    return enc_t, inf_t, dec_t, in_bytes, out_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--vars", type=int, default=2)
    ap.add_argument("--degree", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--csv", type=str, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    backend = CKKSBackend(domain=(0.0, 10.0), degree=args.degree)
    setup_s = time.perf_counter() - t0
    print(f"context setup: {setup_s * 1000:.1f} ms  (degree={args.degree})\n")

    header = f"{'rules':>6} {'encrypt(ms)':>12} {'infer(ms)':>12} {'decrypt(ms)':>12} {'in(KB)':>8} {'out(KB)':>8} {'max.err':>9}"
    print(header)
    rows = []
    for n in args.rules:
        variables, rb = build_fis(n, n_vars=args.vars)
        inputs = {f"x{vi}": 3.0 + vi for vi in range(args.vars)}

        enc_t, inf_t, dec_t, in_b, out_b = bench_one(backend, variables, rb, inputs, args.repeats)

        plain = SugenoEngine(variables, rb, PlaintextBackend())
        enc_eng = SugenoEngine(variables, rb, backend)
        err = abs(plain.infer(inputs) - enc_eng.infer(inputs))

        e_m, e_s = _stats(enc_t)
        i_m, i_s = _stats(inf_t)
        d_m, d_s = _stats(dec_t)
        print(f"{n:>6} {e_m*1000:>8.1f}±{e_s*1000:<3.0f} {i_m*1000:>8.1f}±{i_s*1000:<3.0f} "
              f"{d_m*1000:>8.1f}±{d_s*1000:<3.0f} {in_b/1024:>8.1f} {out_b/1024:>8.1f} {err:>9.4f}")
        rows.append({
            "rules": n, "encrypt_ms": e_m * 1000, "infer_ms": i_m * 1000,
            "decrypt_ms": d_m * 1000, "in_bytes": in_b, "out_bytes": out_b,
            "max_abs_err": err,
        })

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
