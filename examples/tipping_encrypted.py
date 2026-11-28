"""Encrypted tipping demo: same FIS, run under CKKS, compared to plaintext.

Requires TenSEAL:  pip install tenseal

The client's (service, food) input is encrypted. The server evaluates the
fuzzy rule base on the ciphertext and returns encrypted numerator and
denominator. The client decrypts and divides to get the tip.
"""
import os, sys
_r = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [p for p in (_r, os.path.join(_r, "src")) if p not in sys.path]

from secfuzzy import PlaintextBackend, SugenoEngine
from secfuzzy.backends.ckks import CKKSBackend
from tipping import build_engine  # reuse the same FIS definition


def main():
    plain = build_engine(PlaintextBackend())

    # Gaussian sets live on the 0..10 input domain; degree-6 poly approx
    # on the rescaled [-1, 1] variable.
    ckks = CKKSBackend(domain=(0.0, 10.0), degree=6)
    enc = build_engine(ckks)

    print(f"{'service':>8} {'food':>6} {'plaintext':>10} {'encrypted':>10} {'abs.err':>9}")
    for s, f in [(2.0, 1.0), (5.0, 5.0), (9.0, 9.0)]:
        p = plain.infer({"service": s, "food": f})
        e = enc.infer({"service": s, "food": f})
        print(f"{s:>8.1f} {f:>6.1f} {p:>10.3f} {e:>10.3f} {abs(p - e):>9.4f}")


if __name__ == "__main__":
    main()
