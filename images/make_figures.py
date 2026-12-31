"""Draws the figures in WRITEUP.md.  Run: python images/make_figures.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).parent
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BASE, OURS = "#257de0", "#f47230"           # inherited vs added by us
BASE_BG, OURS_BG = "#e9f2fd", "#fdeee6"
PRIV, PUB = "#6a4ce2", "#a8a8a8"            # private is the focus, public is context
plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 11, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.dpi": 170,
})

NAN = float("nan")
# (label, public, private) in submission order; NAN = submission error
SUBS = [
    ("f01", 29.40, 28.45), ("f02", 23.97, 26.99), ("f03", 26.70, 27.72), ("f04", 22.89, 30.47),
    ("f01\n(rerun)", NAN, NAN), ("f01\n(rerun)", 25.59, 32.01), ("s03", 24.72, 29.80),
    ("a04", 21.47, 27.67), ("f01\n(rerun)", 0.00, 0.00), ("f03\n(rerun)", 29.22, 28.79),
    ("f05", 23.38, 35.05), ("A11", 25.91, 29.34), ("B06b", 31.35, 30.39), ("B09", 19.57, 28.48),
    ("B12", 27.98, 26.81), ("B13", 29.65, 35.17), ("B13\n(rerun)", 28.06, 33.30),
]
# (label, KV format, concurrent games, total tok/s, single-stream tok/s)
SPEED = [("a04", "FP8", 10, 922, 98), ("B06b", "NVFP4", 12, 1046, 89), ("B13", "NVFP4", 13, 1078, 86)]
# (label, mean score on the 25 public games)
DEV = [("Baseline (xhigh effort)", 42.70), ("Medium effort", 43.09),
       ("Auto-probe actions when stuck", 40.03), ("Low effort", 15.94)]


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def box(ax, x, y, w, h, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center", weight="semibold", fontsize=11.5)
    ax.text(x + w / 2, y + (h - 0.5) / 2, body, ha="center", va="center", color=INK2, fontsize=9.6, linespacing=1.4)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.5, color=INK2, shrinkA=0, shrinkB=0))


def fig_architecture():
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.set_xlim(-0.05, 14.45); ax.set_ylim(0, 5.55); ax.axis("off")
    w, xs = 2.7, [0, 3.9, 7.8, 11.7]
    top = [("Kaggle gateway", "110 hidden games\n9-hour limit"),
           ("Scheduler", "ranks games by\nexpected score gain"),
           ("Agent, one per game", "grid image + diff image,\nanalyzes in Python,\ncalls action([...])"),
           ("SGLang server", "Qwen3.8-Flash-Next\nW4A16 + MTP\nRTX PRO 6000, 96 GB")]
    ours = [("Keepalive", "RESET every 7 min\nwhile the model loads"),
            ("13 games, not 10", "levels past 85k tokens\nlose priority"),
            ("Fast, safe state", "compact JSON + RAM copy,\ncrashed games reopened\nup to 3 times"),
            ("4-bit KV cache", "CUDA graphs for batch 7–13,\ntwo tokenizer processes")]
    for x, t, o in zip(xs, top, ours):
        box(ax, x, 2.95, w, 1.6, *t, *(("#f4f4f4", AXIS) if x == 0 else (BASE_BG, BASE)))
        box(ax, x, 0.25, w, 1.6, *o, OURS_BG, OURS)
        ax.plot([x + w / 2] * 2, [1.85, 2.95], color=AXIS, lw=1.5)
    for x, a, b in zip(xs, ["frames", "free slot", "prompt"], ["actions", "actions", "tokens"]):
        l, r = x + w, x + w + 1.2
        arrow(ax, (l, 3.95), (r, 3.95)); arrow(ax, (r, 3.5), (l, 3.5))
        ax.text((l + r) / 2, 4.03, a, ha="center", va="bottom", fontsize=9.6, color=INK2)
        ax.text((l + r) / 2, 3.42, b, ha="center", va="top", fontsize=9.6, color=INK2)
    for x, fc, ec, t in [(0, BASE_BG, BASE, "Base system"), (2.4, OURS_BG, OURS, "Added in our solution")]:
        ax.add_patch(FancyBboxPatch((x, 5.12), .28, .22, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=1.2))
        ax.text(x + .42, 5.23, t, va="center", fontsize=10.5)
    save(fig, "fig1_architecture.png")


def fig_throughput():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 2.7), sharey=True)
    names = [f"{n}: {g} games, {kv} KV" for n, kv, g, _, _ in SPEED]
    for ax, col, title, lim in [(axes[0], 3, "Total tokens/s", 1250), (axes[1], 4, "Single-stream tokens/s", 115)]:
        v = [s[col] for s in SPEED]
        ax.barh(range(3), v, height=0.45, color=BASE)
        for i, a in enumerate(v):
            ax.text(a + lim * .012, i, f"{a:,}", va="center", weight="semibold")
        ax.set_title(title, loc="left", fontsize=12, weight="semibold", pad=8)
        ax.set_xlim(0, lim); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.tick_params(length=0)
    axes[0].set_yticks(range(3), names, color=INK); axes[0].invert_yaxis()
    fig.tight_layout(w_pad=3)
    save(fig, "fig2_throughput.png")


def fig_progress():
    fig, ax = plt.subplots(figsize=(12, 5.0))
    x = list(range(len(SUBS)))
    ax.plot(x, [s[1] for s in SUBS], "-o", color=PUB, lw=2, ms=8, mec="white", mew=1.5, label="Public")
    ax.plot(x, [s[2] for s in SUBS], "-o", color=PRIV, lw=2, ms=9, mec="white", mew=1.5, label="Private", clip_on=False, zorder=3)
    ax.annotate("error", (4, 0), (0, 5), textcoords="offset points", ha="center", color=INK2, fontsize=10)
    ax.annotate("0.00", (8, 0), (12, 5), textcoords="offset points", ha="left", weight="semibold")
    ax.annotate("35.05", (10, 35.05), (0, 9), textcoords="offset points", ha="center")
    ax.annotate("35.17", (15, 35.17), (0, 9), textcoords="offset points", ha="center", weight="semibold")
    ax.annotate("f01 + keepalive", (10, 35.05), (0, 25), textcoords="offset points", ha="center", fontsize=10, color=INK2)
    ax.annotate("12 games,\n4-bit KV", (12, 31.35), (0, 28), textcoords="offset points", ha="center", fontsize=10,
                color=INK2, arrowprops=dict(arrowstyle="-", color=AXIS))
    ax.annotate("13 games,\nfast state I/O", (15, 35.17), (0, 25), textcoords="offset points", ha="center",
                fontsize=10, color=INK2)
    ax.set_xticks(x, [s[0] for s in SUBS], fontsize=9.5)
    ax.set_ylim(-1.5, 45); ax.set_ylabel("Score"); ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
    ax.tick_params(length=0); ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncols=2, bbox_to_anchor=(0, 1.1))
    save(fig, "fig3_progress.png")


def scored():
    return [(l, a, b) for l, a, b in SUBS if a == a and a > 0]


def fig_scatter():
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for l, a, b in scored():
        ax.plot(a, b, "o", ms=10, color=PRIV if l.startswith("B13") else PUB, mec="white", mew=1.5)
    for l, a, b, dx, ha in [("B13", 29.65, 35.17, 9, "left"), ("B13 (rerun)", 28.06, 33.30, 9, "left"),
                            ("f05", 23.38, 35.05, 9, "left"), ("B09", 19.57, 28.48, 9, "left"),
                            ("B06b", 31.35, 30.39, 0, "center")]:
        ax.annotate(l, (a, b), (dx, 0 if dx else 9), textcoords="offset points", ha=ha, va="center" if dx else "bottom",
                    fontsize=10.5, weight="semibold" if l.startswith("B13") else "normal")
    ax.set_xlim(18, 34); ax.set_ylim(25, 37); ax.set_xlabel("Public score"); ax.set_ylabel("Private score")
    ax.grid(color=GRID, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    save(fig, "fig5_public_private.png")


def fig_dev():
    fig, ax = plt.subplots(figsize=(9.5, 2.7))
    ax.barh(range(len(DEV)), [d[1] for d in DEV], height=0.5, color=BASE)
    for i, (_, v) in enumerate(DEV):
        ax.text(v + .6, i, f"{v:.2f}", va="center", weight="semibold")
    ax.set_yticks(range(len(DEV)), [d[0] for d in DEV], color=INK); ax.invert_yaxis()
    ax.set_xlim(0, 50); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.tick_params(length=0)
    save(fig, "fig4_dev_runs.png")


if __name__ == "__main__":
    fig_architecture(); fig_throughput(); fig_progress(); fig_scatter(); fig_dev()
    import numpy as np
    s = scored(); print(len(s), "scored, r =", round(np.corrcoef([a for _, a, _ in s], [b for *_, b in s])[0, 1], 3))
