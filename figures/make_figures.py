"""Generate the paper's data figures (PNG + SVG) into figures/out/.

Run from the repo root:
    PYTHONPATH=.  python figures/make_figures.py

Figures:
  fig1_membership_approx  - true Gaussian vs the degree-6 polynomial CKKS uses
  fig2_output_fidelity_1d - output vs one input: plaintext vs encrypted + error
  fig3_output_fidelity_2d - output over both inputs: plaintext, encrypted, error

The encrypted path is the real CKKS backend when TenSEAL is installed; without
it, the deterministic polynomial-approximation path is used as a faithful
proxy (CKKS adds only small noise on top, quantified by the benchmark).
"""
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_r = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [p for p in (_r, os.path.join(_r, "src")) if p not in sys.path]

from examples.tipping import build_engine  # noqa: E402
from secfuzzy import PlaintextBackend  # noqa: E402
from secfuzzy.backends.base import Backend  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)
DOMAIN = (0.0, 10.0)
DEGREE = 6


def gauss_poly(center, sigma, domain=DOMAIN, degree=DEGREE):
    lo, hi = domain
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    us = np.linspace(-1, 1, 256)
    xs = mid + half * us
    ys = np.exp(-((xs - center) ** 2) / (2 * sigma * sigma))
    coeffs = np.polyfit(us, ys, degree)  # highest-degree first
    return coeffs, mid, half


class PolyApproxBackend(PlaintextBackend):
    """Plaintext backend whose Gaussian is the degree-6 polynomial (no noise)."""

    name = "poly-approx"

    def __init__(self, domain=DOMAIN, degree=DEGREE):
        self.domain, self.degree, self._cache = domain, degree, {}

    def gaussian(self, x, center, sigma):
        key = (center, sigma)
        if key not in self._cache:
            self._cache[key] = gauss_poly(center, sigma, self.domain, self.degree)
        coeffs, mid, half = self._cache[key]
        return float(np.polyval(coeffs, (x - mid) / half))


def encrypted_backend():
    try:
        from secfuzzy.backends.ckks import CKKSBackend
        return CKKSBackend(domain=DOMAIN, degree=DEGREE), "encrypted (CKKS)"
    except Exception:
        return PolyApproxBackend(), "encrypted path (polynomial)"


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  wrote {name}.png / .svg")


def fig1_membership_approx():
    plain = build_engine(PlaintextBackend())
    xs = np.linspace(*DOMAIN, 300)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, var in zip(axes, ["service", "food"]):
        for label, mf in plain.variables[var].sets.items():
            true = np.exp(-((xs - mf.center) ** 2) / (2 * mf.sigma ** 2))
            coeffs, mid, half = gauss_poly(mf.center, mf.sigma)
            approx = np.polyval(coeffs, (xs - mid) / half)
            line = ax.plot(xs, true, label=f"{label} (true)")[0]
            ax.plot(xs, approx, "--", color=line.get_color(), label=f"{label} (poly)")
        ax.set_title(f"{var}: Gaussian vs degree-{DEGREE} polynomial")
        ax.set_xlabel(var)
        ax.set_ylabel("membership")
        ax.legend(fontsize=7)
    save(fig, "fig1_membership_approx")


def fig2_output_fidelity_1d():
    plain = build_engine(PlaintextBackend())
    enc_backend, enc_label = encrypted_backend()
    enc = build_engine(enc_backend)
    svals = np.linspace(*DOMAIN, 21)
    p = [plain.infer({"service": s, "food": 8.0}) for s in svals]
    e = [enc.infer({"service": s, "food": 8.0}) for s in svals]
    err = np.abs(np.array(p) - np.array(e))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(svals, p, "o-", label="plaintext")
    ax1.plot(svals, e, "x--", label=enc_label)
    ax1.set_ylabel("tip (%)")
    ax1.set_title("Output vs service (food = 8): plaintext vs encrypted")
    ax1.legend()
    ax2.bar(svals, err, width=0.3, color="crimson")
    ax2.set_ylabel("abs error")
    ax2.set_xlabel("service")
    save(fig, "fig2_output_fidelity_1d")


def fig3_output_fidelity_2d():
    plain = build_engine(PlaintextBackend())
    enc = build_engine(PolyApproxBackend())  # fast, deterministic part
    n = 41
    grid = np.linspace(*DOMAIN, n)
    P = np.zeros((n, n))
    E = np.zeros((n, n))
    for i, f in enumerate(grid):
        for j, s in enumerate(grid):
            P[i, j] = plain.infer({"service": s, "food": f})
            E[i, j] = enc.infer({"service": s, "food": f})
    err = np.abs(P - E)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, data, title in zip(
        axes, [P, E, err],
        ["plaintext tip", "encrypted path tip", "abs error"],
    ):
        im = ax.imshow(data, origin="lower", extent=[0, 10, 0, 10], aspect="auto")
        ax.set_title(title)
        ax.set_xlabel("service")
        if ax is axes[0]:
            ax.set_ylabel("food")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Output over both inputs (encrypted path = polynomial; CKKS adds <0.07 noise)")
    save(fig, "fig3_output_fidelity_2d")


if __name__ == "__main__":
    print("Generating figures into figures/out/ ...")
    fig1_membership_approx()
    fig2_output_fidelity_1d()
    fig3_output_fidelity_2d()
    print("Done.")
