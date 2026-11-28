"""Generate the architecture and security data-flow diagrams (PNG + SVG).

Run from the repo root:
    python figures/make_diagrams.py

Outputs into figures/out/:
  fig4_architecture - the four software layers
  fig5_dataflow     - client/server flow showing the server holds only ciphertext
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)

INK = "#1b1b1b"
MUTE = "#5a5a5a"
EDGE = "#8a8a8a"
FILL = "#f2f2f2"
ACCENT = "#2563b0"
SERVER_TINT = "#eef3fa"


def box(ax, x, y, w, h, title, subtitle="", fill=FILL, edge=EDGE, title_color=INK):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
        linewidth=1.3, edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top",
            fontsize=11, fontweight="bold", color=title_color)
    if subtitle:
        ax.text(x + w / 2, y + h - 0.62, subtitle, ha="center", va="top",
                fontsize=8.5, color=MUTE)


def arrow(ax, x0, y0, x1, y1, label="", color=EDGE):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14,
        linewidth=1.4, color=color))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.12, label, ha="center",
                va="bottom", fontsize=8.5, color=color)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  wrote {name}.png / .svg")


def fig4_architecture():
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(5, 9.6, "SecFuzzy architecture", ha="center", fontsize=13, fontweight="bold")

    layers = [
        ("1 · Definition layer", "linguistic variables · membership functions · rules", 7.6),
        ("2 · Inference engine", "fuzzify → fire (t-norm) → aggregate → defuzzify  (abstract ops)", 5.8),
        ("3 · Crypto backend", "Plaintext   ·   CKKS / TenSEAL   ·   Secure-compare / SWIFT", 4.0),
        ("4 · Protocol layer", "client / server orchestration · encoding", 2.2),
    ]
    for title, sub, y in layers:
        box(ax, 1.2, y, 7.6, 1.5, title, sub)
    for y in (7.6, 5.8, 4.0):
        arrow(ax, 5.0, y, 5.0, y - 0.3)

    ax.text(9.0, 6.55, "engine is\nbackend-agnostic", ha="center", va="center",
            fontsize=8.5, color=ACCENT, style="italic")
    save(fig, "fig4_architecture")


def fig5_dataflow():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # server region tint
    ax.add_patch(FancyBboxPatch((6.1, 0.4), 5.5, 5.0,
                 boxstyle="round,pad=0.02,rounding_size=0.1",
                 linewidth=1.2, edgecolor=ACCENT, facecolor=SERVER_TINT))
    ax.text(8.85, 5.1, "SERVER — sees only ciphertext (no secret key)",
            ha="center", fontsize=10, fontweight="bold", color=ACCENT)
    ax.text(2.9, 5.1, "CLIENT  (holds secret key)", ha="center",
            fontsize=10, fontweight="bold", color=INK)

    box(ax, 0.4, 3.4, 2.4, 1.0, "Private input", "plaintext")
    box(ax, 0.4, 1.4, 2.4, 1.0, "Encrypt", "client key")
    arrow(ax, 1.6, 3.4, 1.6, 2.4)

    # server computation box with 4 stages
    box(ax, 6.5, 1.1, 4.7, 3.4, "Homomorphic evaluation", "", fill="white", edge=ACCENT)
    stages = ["1 · Fuzzify  (polynomial membership)",
              "2 · Fire rules  (product t-norm)",
              "3 · Weight  (× public consequent)",
              "4 · Aggregate  (encrypted num, den)"]
    for i, s in enumerate(stages):
        ax.text(6.8, 3.7 - i * 0.62, s, ha="left", va="center", fontsize=9, color=INK)

    arrow(ax, 2.8, 1.9, 6.5, 2.8, "ciphertext", ACCENT)
    arrow(ax, 6.5, 1.5, 2.8, 0.95, "encrypted num, den", ACCENT)

    box(ax, 0.4, 0.4, 2.4, 1.0, "Decrypt + divide", "→ result")

    ax.text(6.0, 0.15, "The plaintext input and output never leave the client.",
            ha="center", fontsize=8.5, color=MUTE, style="italic")
    save(fig, "fig5_dataflow")


if __name__ == "__main__":
    print("Generating diagrams into figures/out/ ...")
    fig4_architecture()
    fig5_dataflow()
    print("Done.")
