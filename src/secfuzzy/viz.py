"""Plotting helpers for the UI (and the paper figures).

These build Matplotlib figures from a config dict, so they can be rendered in
the Streamlit app with ``st.pyplot`` or saved to disk. They depend on
Matplotlib and NumPy; import them only where those are available.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .backends.plaintext import PlaintextBackend  # noqa: E402
from .config import build_engine, membership_from_spec  # noqa: E402


def _domain(config: dict, var: str):
    d = config.get("input_domains", {}).get(var, [0.0, 10.0])
    return float(d[0]), float(d[1])


def _poly_approx(mf, lo: float, hi: float, degree: int, xs):
    """Degree-`degree` polynomial approx of a membership over [lo, hi].

    Mirrors the CKKS backend: fit in the rescaled u = (x - mid) / half on
    [-1, 1], then evaluate. Lets the UI show what the encrypted path computes.
    """
    b = PlaintextBackend()
    mid, half = (lo + hi) / 2.0, (hi - lo) / 2.0
    us = np.linspace(-1.0, 1.0, 256)
    fit_xs = mid + half * us
    ys = np.array([mf.eval(b, float(x)) for x in fit_xs])
    coeffs = np.polyfit(us, ys, degree)
    return np.polyval(coeffs, (np.asarray(xs) - mid) / half)


def plot_memberships(config: dict, approx: Optional[int] = None):
    """One panel per input variable, showing its membership functions.

    If ``approx`` is given, overlay the degree-``approx`` polynomial that the
    CKKS backend actually evaluates (dashed), so the approximation error is
    visible rather than mysterious.
    """
    b = PlaintextBackend()
    var_specs = config.get("variables", {})
    names = list(var_specs.keys())
    n = len(names)
    cols = min(3, n) or 1
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 2.5 * rows), squeeze=False)
    for i, var in enumerate(names):
        ax = axes[i // cols][i % cols]
        lo, hi = _domain(config, var)
        xs = np.linspace(lo, hi, 300)
        for label, spec in var_specs[var].items():
            mf = membership_from_spec(spec)
            line, = ax.plot(xs, [mf.eval(b, float(x)) for x in xs], label=label)
            if approx is not None:
                ax.plot(xs, _poly_approx(mf, lo, hi, approx, xs),
                        linestyle="--", linewidth=1, color=line.get_color(), alpha=0.7)
        ax.set_title(var, fontsize=9)
        ax.set_ylim(-0.1, 1.12)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc="upper right")
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    if approx is not None:
        fig.suptitle(f"solid = exact · dashed = degree-{approx} CKKS approximation",
                     fontsize=8, y=1.02)
    fig.tight_layout()
    return fig


def plot_output_response(config: dict, inputs: Dict[str, float], sweep_var: str,
                         n: int = 81):
    """Output versus one swept input, with the other inputs held at ``inputs``."""
    engine = build_engine(config, PlaintextBackend())
    lo, hi = _domain(config, sweep_var)
    xs = np.linspace(lo, hi, n)
    ys = []
    for x in xs:
        point = dict(inputs)
        point[sweep_var] = float(x)
        try:
            ys.append(engine.infer(point))
        except ZeroDivisionError:  # no rule fires at this point
            ys.append(float("nan"))
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.plot(xs, ys, color="#2563b0")
    ax.axvline(inputs[sweep_var], color="crimson", linestyle="--", linewidth=1,
               label=f"{sweep_var} = {inputs[sweep_var]:.1f}")
    ax.set_xlabel(sweep_var, fontsize=8)
    ax.set_ylabel("output", fontsize=8)
    ax.set_title(f"Output vs {sweep_var}", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def plot_output_surface(config: dict, x_var: str, y_var: str,
                        inputs: Optional[Dict[str, float]] = None, n: int = 41):
    """Output over two inputs as a heatmap (other inputs held at ``inputs``)."""
    engine = build_engine(config, PlaintextBackend())
    lox, hix = _domain(config, x_var)
    loy, hiy = _domain(config, y_var)
    xs = np.linspace(lox, hix, n)
    ys = np.linspace(loy, hiy, n)
    base = dict(inputs or {})
    grid = np.zeros((n, n))
    for i, yv in enumerate(ys):
        for j, xv in enumerate(xs):
            point = dict(base)
            point[x_var] = float(xv)
            point[y_var] = float(yv)
            try:
                grid[i, j] = engine.infer(point)
            except ZeroDivisionError:  # no rule fires at this grid cell
                grid[i, j] = np.nan
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    cmap = plt.get_cmap().copy()
    cmap.set_bad("#dddddd")  # grey for cells where no rule fires
    im = ax.imshow(grid, origin="lower", extent=[lox, hix, loy, hiy],
                   aspect="auto", cmap=cmap)
    ax.set_xlabel(x_var, fontsize=8)
    ax.set_ylabel(y_var, fontsize=8)
    ax.set_title("Output surface", fontsize=9)
    ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig
