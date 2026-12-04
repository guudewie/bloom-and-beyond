"""Draw the Chapter 5, Chapter 6 and appendix figures as vector PDFs.

Each figure is drawn at its printed width, so include it unscaled and its text keeps the size set
here. Captions live in LaTeX. Only winners' and baselines' test scores are shown.

Usage:
    uv run python -m analysis.figures                      # all figures, into analysis/figures/
    uv run python -m analysis.figures --only query-types   # one figure
    uv run python -m analysis.figures --textwidth 14.6
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from analysis.data import ARMS, CELLS, METHODS, Winner, baseline, spend, traces, winners  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
CM = 1 / 2.54

# The two colours look alike in grayscale; the marker shape keeps the methods apart in print.
COLOR = {"cc": "#eb6834", "sh": "#2a78d6"}
MARKER = {"cc": "o", "sh": "s"}
INK, INK2, MUTED, GRID = "#1a1a1a", "#52514e", "#898781", "#e1e0d9"
TOKENS = [("output", "output (thinking included)", "#3d3c39"), ("input", "uncached input", "#7d7b75"),
          ("write", "cache writes", "#aeada5"), ("read", "cache reads", "#d6d5cd")]


def style(usetex: bool) -> None:
    plt.rcParams.update({
        "text.usetex": usetex,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "legend.frameon": False, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def by(ws: list[Winner], arm: str, method: str) -> list[Winner]:
    return sorted((w for w in ws if w.arm == arm and w.method == method), key=lambda w: w.run)


def legend_items(extra: list = ()) -> list:
    return [Line2D([], [], ls="", marker=MARKER[m], color=COLOR[m], ms=5, label=f"{METHODS[m]} winner")
            for m in ("cc", "sh")] + list(extra)


# ---------- Figure 5.1: test score of every winner against the baselines ----------
def fmt3(v: float) -> str:
    return f"{v:.3f}".lstrip("0")


def scores(ws: list[Winner], width: float) -> plt.Figure:
    """Every winner's test score against both baselines, one lane per method and arm."""
    TITLE, REF, LANE, GAP = 0.85, 0.55, 1.0, 0.55
    fig, ax = plt.subplots(figsize=(width, width * 0.62), layout="constrained")
    y, ticks, labels = 0.0, [], []
    for arm, a in ARMS.items():
        b, plain = baseline(arm).score, baseline(arm, "plain").score
        title_y = y
        lane_top = y - TITLE - REF
        lanes = [lane_top - LANE * (k + 0.5) for k in range(2)]
        bottom = lane_top - 2 * LANE
        ax.text(-0.2, title_y - 0.35, a["name"], transform=ax.get_yaxis_transform(), ha="left", va="center",
                color=INK, fontsize=9, fontweight="bold")
        ax.plot([plain, plain], [lane_top + 0.15, bottom + 0.1], color=MUTED, lw=1, ls=(0, (2, 2)), zorder=2)
        ax.text(plain - 0.006, lane_top + 0.3, f"plain {fmt3(plain)}", ha="right", va="center", color=MUTED, fontsize=7.5)
        ax.plot([b, b], [lane_top + 0.15, bottom + 0.1], color=INK, lw=1.4, zorder=2)
        ax.text(b + 0.006, lane_top + 0.3, f"baseline {fmt3(b)}", ha="left", va="center", color=INK2, fontsize=7.5)
        for ly, m in zip(lanes, ("cc", "sh")):
            ax.axhline(ly, color=GRID, lw=0.8, zorder=1)
            xs = [w.own.score for w in by(ws, arm, m)]
            ax.scatter(xs, [ly] * 3, marker=MARKER[m], color=COLOR[m], s=26, zorder=3, edgecolor="white", lw=0.6)
            ax.text(max(xs) + 0.012, ly, f"mean {fmt3(sum(xs) / 3)}", ha="left", va="center", color=INK, fontsize=7.5)
            ticks.append(ly)
            labels.append(METHODS[m])
        y = bottom - GAP
    ax.set_xlim(0.4, 1.0)
    ax.set_xticks([0.4 + 0.1 * k for k in range(7)], [f"{0.4 + 0.1 * k:.1f}" for k in range(7)])
    ax.set_ylim(y + GAP * 0.4, 0.15)
    ax.set_yticks(ticks, labels)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("test score: share of the pruning potential reached")
    return fig


# ---------- Figure 5.2: training fitness against test score ----------
def fitness_vs_test(ws: list[Winner], width: float) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(width, width * 0.46), layout="constrained")
    for ax, (title, arms, lim, step) in zip(axes, (
            ("Wikipedia dataset (Military history, Wikipedia)", ("military_history", "wikipedia"), (0.52, 0.68), 0.04),
            ("Code dataset (Python, code)", ("python", "code"), (0.82, 0.94), 0.03))):
        ax.plot(lim, lim, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
        for w in ws:
            if w.arm in arms:
                ax.scatter(w.fitness, w.own.score, marker=MARKER[w.method], color=COLOR[w.method], s=22,
                           zorder=3, edgecolor="white", lw=0.5)
        ax.set_xlim(lim), ax.set_ylim(lim), ax.set_aspect("equal")
        ticks = [round(lim[0] + i * step, 2) for i in range(round((lim[1] - lim[0]) / step) + 1)]
        ax.set_xticks(ticks), ax.set_yticks(ticks)
        ax.set_title(title)
        ax.set_xlabel("training fitness")
        ax.set_ylabel("test score")
    fig.legend(handles=legend_items([Line2D([], [], color=MUTED, lw=0.8, ls=(0, (3, 3)), label="test = training")]),
               loc="outside upper center", ncol=3)
    return fig


# ---------- Figure 5.3: test score per query type ----------
def query_types(ws: list[Winner], width: float, cells: str) -> plt.Figure:
    """Test score per query type. By default each method's winner with the highest training fitness,
    so the choice never looks at test data; Table A.2 lists all 24."""
    fig, axes = plt.subplots(2, 2, figsize=(width, width * 0.8), sharex=True, layout="constrained")
    gap = 1.1  # room for each selectivity group's name
    ys = [-(i + (i // 3) * gap) for i in range(len(CELLS))]
    for ax, (arm, a) in zip(axes.flat, ARMS.items()):
        b = baseline(arm).cells
        for i, c in enumerate(CELLS):
            y = ys[i]
            shown = [max(by(ws, arm, m), key=lambda w: w.fitness) for m in ("cc", "sh")] if cells == "best" \
                else [w for w in ws if w.arm == arm]
            vals = [b[c]] + [w.own.cells[c] for w in shown]
            ax.plot([min(vals), max(vals)], [y, y], color=GRID, lw=2.2, solid_capstyle="round", zorder=1)
            ax.plot([b[c]] * 2, [y - 0.32, y + 0.32], color=INK, lw=1.3, zorder=2)
            for m, dy in (("sh", 0.0), ("cc", 0.0)):
                three = by(ws, arm, m)
                if cells == "best":
                    v = max(three, key=lambda w: w.fitness).own.cells[c]
                else:
                    v = sum(w.own.cells[c] for w in three) / 3
                ax.scatter(v, y + dy, marker=MARKER[m], s=22, color=COLOR[m], edgecolor="white", lw=0.5, zorder=4)
        ax.set_yticks(ys, [f"{c.split('/')[0]} B" for c in CELLS])
        for k, s in enumerate(("absent", "rare", "medium", "common")):
            ax.text(0.005, ys[3 * k] + 0.75, s, transform=ax.get_yaxis_transform(),
                    ha="left", va="center", color=INK, fontsize=8, style="italic")
        ax.set_xlim(0, 1)
        ax.set_ylim(ys[-1] - 0.6, ys[0] + 1.2)
        ax.spines["left"].set_visible(False)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(a["name"])
    for ax in axes[1]:
        ax.set_xlabel("test score")
    what = "highest training fitness" if cells == "best" else "mean of three"
    extra = [Line2D([], [], color=INK, lw=1.3, marker="|", ls="", ms=8, label="baseline")]
    fig.legend(handles=[Line2D([], [], ls="", marker=MARKER[m], color=COLOR[m], ms=5, label=f"{METHODS[m]}, {what}")
                        for m in ("cc", "sh")] + extra,
               loc="outside upper center", ncol=4, handletextpad=0.3, columnspacing=1.2)
    return fig


# ---------- Figure 5.4: best-so-far fitness against cumulative cost ----------
def dollars(v: float) -> str:
    return f"\\${v:g}" if plt.rcParams["text.usetex"] else f"${v:g}"


def bsf_at(t, x: float) -> float:
    """A run's best fitness after spending x dollars."""
    v = t.seed
    for c, f in t.best_so_far():
        if c <= x:
            v = f
    return v


def spread(ys: list[float], gap: float) -> list[float]:
    """Move label heights apart until they are at least `gap` apart, each staying near its line."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = [ys[i] for i in order]
    for _ in range(50):
        for k in range(1, len(out)):
            if out[k] - out[k - 1] < gap:
                mid = (out[k] + out[k - 1]) / 2
                out[k - 1], out[k] = mid - gap / 2, mid + gap / 2
    placed = [0.0] * len(ys)
    for k, i in enumerate(order):
        placed[i] = out[k]
    return placed


def run_line(ax, t, **kw) -> list[tuple[float, float]]:
    steps = t.best_so_far()
    xs, ys = [x for x, _ in steps], [y for _, y in steps]
    ax.step(xs + [t.total], ys + [ys[-1]], where="post", **kw)
    return steps


def progress(width: float) -> plt.Figure:
    """Best-so-far fitness against cost, a row per arm and a column per method. The other method's
    runs are drawn in light gray behind, for comparison."""
    ts = traces()
    fig, axes = plt.subplots(4, 2, figsize=(width, width * 0.85), sharex=True, sharey="row", layout="constrained")
    for row, (arm, a) in zip(axes, ARMS.items()):
        mine = [t for t in ts if t.arm == arm]
        lo = min(t.seed for t in mine)
        hi = max(y for t in mine for _, y in t.best_so_far())
        pad = (hi - lo) * 0.06
        for ax, m in zip(row, ("cc", "sh")):
            for t in mine:
                if t.method != m:
                    run_line(ax, t, color="#c9c8c0", lw=0.8, zorder=1)
            own = sorted((t for t in mine if t.method == m), key=lambda t: t.run)
            for t in own:
                steps = run_line(ax, t, color=COLOR[m], lw=1.2, zorder=3)
                ax.scatter([x for x, _ in steps[1:]], [y for _, y in steps[1:]], marker=MARKER[m], s=10,
                           color=COLOR[m], edgecolor="white", lw=0.4, zorder=4)
            ends = [t.best_so_far()[-1][1] for t in own]
            for t, y0, y in zip(own, ends, spread(ends, (hi - lo + 2 * pad) * 0.085)):
                ax.annotate(t.run[-2:], xy=(t.total, y0), xytext=(5.4, y), ha="left", va="center", fontsize=7,
                            color=INK2, annotation_clip=False,
                            arrowprops=dict(arrowstyle="-", color=GRID, lw=0.6, shrinkA=1, shrinkB=1))
            ax.set_ylim(lo - pad, hi + pad)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".lstrip("0"))
            ax.set_xlim(0, 5.3)
            ax.set_xticks(range(6), [dollars(v) for v in range(6)])
        row[0].set_ylabel(a["name"])
    for ax, m in zip(axes[0], ("cc", "sh")):
        ax.set_title(METHODS[m])
    for ax in axes[-1]:
        ax.set_xlabel("cumulative cost")
    fig.supylabel("best-so-far fitness", fontsize=9)
    return fig


# ---------- Figure 5.5: each run's cost and tokens by token type ----------
def budget(width: float) -> plt.Figure:
    """Each run's spend by token type, in dollars and in tokens. Both are needed: a cache read costs
    a twentieth of new input, so equal dollars can mean very different token counts."""
    rows = sorted(spend(), key=lambda s: (s.method != "cc", list(ARMS).index(s.arm), s.run))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(width, width * 0.62), sharey=True, layout="constrained")
    ys = [-(i + (i // 12) * 1.2) for i in range(len(rows))]
    for y, s in zip(ys, rows):
        left = left2 = 0.0
        for key, _, color in TOKENS:
            ax.barh(y, s.usd[key], left=left, height=0.72, color=color, lw=0)
            ax2.barh(y, s.tokens[key] / 1e6, left=left2, height=0.72, color=color, lw=0)
            left += s.usd[key]
            left2 += s.tokens[key] / 1e6
    ax.set_yticks(ys, [s.run for s in rows], fontsize=7)
    for k, m in enumerate(("cc", "sh")):
        ax.text(-0.26, (ys[12 * k] + ys[12 * k + 11]) / 2, METHODS[m], transform=ax.get_yaxis_transform(),
                ha="right", va="center", rotation=90, color=INK)
    ax.set_xlim(0, 5.5)
    ax.set_xticks(range(6), [dollars(v) for v in range(6)])
    ax.set_xlabel("cost at Opus 5.5 list prices")
    ax2.set_xlim(0, 10)
    ax2.set_xlabel("tokens (millions)")
    for a in (ax, ax2):
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(color=c, label=lab) for _, lab, c in TOKENS], loc="outside upper center",
               ncol=4, handlelength=1.2, columnspacing=1.2)
    return fig


# ---------- Figure 5.6: gain over the baseline on both arms ----------
def transfer(ws: list[Winner], width: float) -> plt.Figure:
    """Each winner's gain over the baseline, as an arrow from the arm it searched on to the other
    arm of its dataset."""
    pairs = [("military_history", "wikipedia", "Wikipedia pair"), ("python", "code", "Code pair")]
    fig, axes = plt.subplots(2, 2, figsize=(width, width * 0.78), sharey=True, layout="constrained")
    for row, (sub, full, name) in zip(axes, pairs):
        for ax, searched in zip(row, (sub, full)):
            other = full if searched == sub else sub
            xs = {sub: 0.0, full: 1.0}
            for x, arm, kind in ((0.0, sub, "subset"), (1.0, full, "full dataset")):
                ax.axvline(x, color=MUTED, lw=0.6, zorder=1)
                ax.text(x, 1.10, ARMS[arm]["name"], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        color=INK, fontsize=8.5, fontweight="bold")
                ax.text(x, 1.02, kind, transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=MUTED, fontsize=7.5)
            for m in ("cc", "sh"):
                for w in by(ws, searched, m):
                    g0 = w.own.score - baseline(searched).score
                    g1 = w.other.score - baseline(other).score
                    x0, x1 = xs[searched], xs[other]
                    ax.annotate("", xy=(x1, g1), xytext=(x0, g0),
                                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.22", color=COLOR[m],
                                                lw=1.3, shrinkA=0, shrinkB=0), zorder=2)
                    ax.scatter(x0, g0, marker=MARKER[m], color=COLOR[m], s=20, zorder=3, edgecolor="white", lw=0.5)
            ax.set_xlim(-0.18, 1.18)
            ax.set_ylim(0.045, 0.21)
            ax.set_yticks([0.05, 0.10, 0.15, 0.20], ["+.05", "+.10", "+.15", "+.20"])
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.set_title(f"{name}: searched on {ARMS[searched]['name']}", pad=30, fontsize=9)
        row[0].set_ylabel("gain over the arm's baseline")
    fig.legend(handles=[Line2D([], [], color=COLOR[m], lw=1.3, marker=MARKER[m], ms=4, label=f"{METHODS[m]} winner")
                        for m in ("cc", "sh")], loc="outside upper center", ncol=2)
    return fig


# ---------- Chapter 6 ----------
# Time to read one 250 KB partition, in ms (Section 6.3). Object storage: 30 ms latency plus 0.24 MiB
# at 20 ms/MiB (Durner et al., 2023). In memory: DuckDB scanned 1,720 partitions in 82 ms on 10 cores.
SCAN_MS = {"object storage": 35.0, "in memory": 0.48}


def best_by_fitness(ws: list[Winner], arm: str, method: str) -> Winner:
    return max(by(ws, arm, method), key=lambda w: w.fitness)


def panels(width: float, ratio: float, **kw):
    fig, axes = plt.subplots(2, 2, figsize=(width, width * ratio), layout="constrained", **kw)
    for ax, (arm, a) in zip(axes.flat, ARMS.items()):
        ax.set_title(a["name"])
    return fig, axes


def fitness_floor(ps, arm: str) -> tuple[float, float]:
    """A panel's y-range, from just below the seed to just above the best program."""
    mine = [p for p in ps if p.arm == arm and p.sound]
    seed = min(p.fitness for p in mine if p.seed)
    hi = max(p.fitness for p in mine)
    pad = (hi - seed) * 0.12
    return seed - 2 * pad, hi + pad


# ---------- Figure 6.1: every candidate by cost ----------
def candidates(width: float) -> plt.Figure:
    from analysis.data import programs
    ps, ts = programs(), traces()
    fig, axes = panels(width, 0.78, sharex=True)
    for ax, arm in zip(axes.flat, ARMS):
        lo, hi = fitness_floor(ps, arm)
        seed = next(t.seed for t in ts if t.arm == arm)
        ax.axhline(seed, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
        for m, size, alpha in (("sh", 7, 0.55), ("cc", 16, 0.95)):
            xs, ys, fx = [], [], []
            for t in ts:
                if t.arm != arm or t.method != m:
                    continue
                for c in t.candidates:
                    if c.fitness is None:
                        fx.append(c.usd)
                    else:
                        xs.append(c.usd)
                        ys.append(max(c.fitness, lo + (hi - lo) * 0.02))
            ax.scatter(xs, ys, marker=MARKER[m], s=size, color=COLOR[m], alpha=alpha, edgecolor="white", lw=0.3, zorder=3)
            ax.scatter(fx, [lo + (hi - lo) * 0.02] * len(fx), marker="x", s=14, color=COLOR[m], lw=0.9, zorder=4)
        ax.set_ylim(lo, hi)
        ax.set_xlim(0, 5.3)
        ax.set_xticks(range(6), [dollars(v) for v in range(6)])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".lstrip("0"))
    for ax in axes[1]:
        ax.set_xlabel("cumulative cost when scored")
    for ax in axes[:, 0]:
        ax.set_ylabel("training fitness")
    fig.legend(handles=[Line2D([], [], ls="", marker=MARKER["cc"], color=COLOR["cc"], ms=5, label="Claude Code submission"),
                        Line2D([], [], ls="", marker=MARKER["sh"], color=COLOR["sh"], ms=4, label="ShinkaEvolve program"),
                        Line2D([], [], ls="", marker="x", color=INK2, ms=5, label="scored 0"),
                        Line2D([], [], color=MUTED, lw=0.7, ls=(0, (2, 2)), label="seed")],
               loc="outside upper center", ncol=4, handletextpad=0.3, columnspacing=1.2)
    return fig


# ---------- Figure 6.1: distinct n-grams per partition by n-gram length ----------
SUBSET = "#7a4fc4"


def distinct_ngrams(width: float) -> plt.Figure:
    """Distinct n-grams per partition against the metadata budget. Reads `ngrams.json`, which
    `analysis/ngrams.py` writes, so it needs no data."""
    import json
    from scoring.evaluator import BUDGET_BYTES
    d = json.loads((Path(__file__).resolve().parent / "ngrams.json").read_text())
    ns, q = d["ns"], d["percentiles"]
    lo, mid, hi = q.index(25), q.index(50), q.index(75)
    bits = BUDGET_BYTES * 8
    fig, axes = plt.subplots(1, 2, figsize=(width, width * 0.42), sharey=True, layout="constrained")
    for ax, (title, full, sub) in zip(axes, (("Wikipedia dataset", "wikipedia", "military_history"),
                                             ("Code dataset", "code", "python"))):
        ax.axhline(bits, color=MUTED, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
        ax.text(ns[-1], bits, f"budget {bits:,} bits", ha="right", va="bottom", color=INK2, fontsize=7.5)
        lines = ((full, INK2, "-"), (sub, SUBSET, (0, (4, 1.5))))
        ends = [d["arms"][arm]["distinct"][str(ns[-1])][mid] for arm, _, _ in lines]
        for (arm, color, ls), y in zip(lines, spread(ends, 16_000)):
            p = [d["arms"][arm]["distinct"][str(n)] for n in ns]
            ax.fill_between(ns, [v[lo] for v in p], [v[hi] for v in p], color=color, alpha=0.15, lw=0, zorder=2)
            ax.plot(ns, [v[mid] for v in p], color=color, lw=1.4, ls=ls, zorder=3)
            ax.text(ns[-1] + 0.25, y, ARMS[arm]["name"], ha="left", va="center", fontsize=7.5, color=color, clip_on=False)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
        ax.set_xlim(ns[0], ns[-1])
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.set_xlabel("n-gram length (bytes)")
        ax.set_ylim(0, 250_000)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0")
    axes[0].set_ylabel("distinct n-grams per partition")
    fig.legend(handles=[Line2D([], [], color=INK2, lw=1.4, label="full dataset (median)"),
                        Line2D([], [], color=SUBSET, lw=1.4, ls=(0, (4, 1.5)), label="subset (median)"),
                        Patch(color=MUTED, alpha=0.3, lw=0, label="middle half of partitions")],
               loc="outside upper center", ncol=3, handlelength=1.8, columnspacing=1.2)
    return fig


# ---------- Figures 6.2, 6.5 and A.1: shared summary size, build time or check time against training fitness ----------
def program_scatter(width: float, field: str, label: str, ticks: list[float]) -> plt.Figure:
    from analysis.data import programs
    ps = programs()
    win = {w.run: w.fitness for w in winners()}
    fig, axes = panels(width, 0.78, sharex=True)
    for ax, arm in zip(axes.flat, ARMS):
        lo, hi = fitness_floor(ps, arm)
        mine = [p for p in ps if p.arm == arm and p.sound and getattr(p, field)]
        seed = next(p for p in mine if p.seed)
        ax.axhline(seed.fitness, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
        for m, size, alpha in (("sh", 7, 0.45), ("cc", 14, 0.9)):
            own = [p for p in mine if p.method == m and not p.seed]
            ax.scatter([getattr(p, field) for p in own], [max(p.fitness, lo + (hi - lo) * 0.02) for p in own],
                       marker=MARKER[m], s=size, color=COLOR[m], alpha=alpha, edgecolor="white", lw=0.3, zorder=3)
            best = [p for p in own if abs(p.fitness - win[p.run]) < 1e-9]
            ax.scatter([getattr(p, field) for p in best], [p.fitness for p in best], marker=MARKER[m], s=34,
                       color=COLOR[m], edgecolor=INK, lw=0.9, zorder=5)
        ax.scatter([getattr(seed, field)], [seed.fitness], marker="D", s=22, color="white", edgecolor=INK, lw=1, zorder=6)
        ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".lstrip("0"))
    for ax in axes[1]:
        ax.set_xlabel(label)
    for ax in axes[:, 0]:
        ax.set_ylabel("training fitness")
    fig.legend(handles=[Line2D([], [], ls="", marker=MARKER["cc"], color=COLOR["cc"], ms=5, label="Claude Code"),
                        Line2D([], [], ls="", marker=MARKER["sh"], color=COLOR["sh"], ms=4, label="ShinkaEvolve"),
                        Line2D([], [], ls="", marker="o", color="white", markeredgecolor=INK, ms=6, label="a run's winner"),
                        Line2D([], [], ls="", marker="D", color="white", markeredgecolor=INK, ms=4.5, label="seed")],
               loc="outside upper center", ncol=4, handletextpad=0.3, columnspacing=1.2)
    return fig


# ---------- Figure 6.3: CPU per run ----------
def cpu_use(width: float) -> plt.Figure:
    from analysis.data import cpu
    rows = sorted(cpu(), key=lambda c: (c.method != "cc", list(ARMS).index(c.arm), c.run))
    fig, ax = plt.subplots(figsize=(width, width * 0.62), layout="constrained")
    ys = [-(i + (i // 12) * 1.2) for i in range(len(rows))]
    for y, c in zip(ys, rows):
        ax.barh(y, c.scoring, height=0.72, color="#3d3c39", lw=0)
        ax.barh(y, c.sandbox, left=c.scoring, height=0.72, color="#aeada5", lw=0)
    ax.set_yticks(ys, [c.run for c in rows], fontsize=7)
    for k, m in enumerate(("cc", "sh")):
        ax.text(-0.13, (ys[12 * k] + ys[12 * k + 11]) / 2, METHODS[m], transform=ax.get_yaxis_transform(),
                ha="right", va="center", rotation=90, color=INK)
    ax.set_xlim(0, 10)
    ax.set_xlabel("CPU core-hours per run")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(color="#3d3c39", label="scoring candidates on Modal"),
                        Patch(color="#aeada5", label="the agent's own scripts in its sandbox")],
               loc="outside upper center", ncol=2, handlelength=1.2, columnspacing=1.2)
    return fig


# ---------- Figure 6.4: upper-bound speedup over the baseline ----------
def speedup(width: float) -> plt.Figure:
    from analysis.data import production
    P = {p.run: p for p in production() if p.run != "baseline"}
    B = {p.arm: p for p in production() if p.run == "baseline"}
    fig, ax = plt.subplots(figsize=(width, width * 0.5), layout="constrained")
    ticks, labels, y = [], [], 0.0
    for arm, a in ARMS.items():
        for m in ("cc", "sh"):
            xs = [(1 - B[arm].skip) / (1 - P[r].skip) for r in sorted(P) if r[:2] == m and P[r].arm == arm]
            ax.axhline(y, color=GRID, lw=0.8, zorder=1)
            ax.scatter(xs, [y] * len(xs), marker=MARKER[m], color=COLOR[m], s=26, edgecolor="white", lw=0.6, zorder=3)
            ticks.append(y)
            labels.append(f"{a['name']}, {METHODS[m]}")
            y -= 1
        y -= 0.6
    ax.axvline(1.0, color=INK, lw=1.4, zorder=2)
    ax.text(1.004, 0.6, "baseline", color=INK2, fontsize=7.5, va="center")
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y + 0.9, 1.0)
    ax.set_xlim(0.98, 1.5)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}" + r"$\times$")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("speedup over the baseline if reading partitions were the only cost")
    return fig


def net_saving_lines(arm: str, scan_ms: float):
    """(run, method, extra build ms, saving per query in ms) of each winner on the arm, against the baseline."""
    from analysis.data import production
    ps = production()
    b = next(p for p in ps if p.run == "baseline" and p.arm == arm)
    return [(p.run, p.run[:2], p.build_ms - b.build_ms, (p.skip - b.skip) * scan_ms - (p.check_ms - b.check_ms))
            for p in ps if p.run != "baseline" and p.arm == arm]


def crossover(ws: list[Winner], arm: str, scan_ms: float) -> tuple[float, float]:
    """Where the two methods' best winners break even: (queries, net saving there)."""
    lines = {r: (db, s) for r, _, db, s in net_saving_lines(arm, scan_ms)}
    (db1, s1), (db2, s2) = (lines[best_by_fitness(ws, arm, m).run] for m in ("cc", "sh"))
    n = (db1 - db2) / (s1 - s2)
    return n, n * s1 - db1


# ---------- Figure 6.6: net saving against the number of queries ----------
def net_saving(ws: list[Winner], width: float, storage: str) -> plt.Figure:
    scan = SCAN_MS[storage]
    fig, axes = panels(width, 0.78)
    for ax, arm in zip(axes.flat, ARMS):
        lines = net_saving_lines(arm, scan)
        n_x, y_x = crossover(ws, arm, scan)
        xmax = max(1.35 * n_x, 1.15 * max(db / s for _, _, db, s in lines))
        best = {best_by_fitness(ws, arm, m).run for m in ("cc", "sh")}
        ax.axhline(0, color=INK, lw=0.8, zorder=2)
        for run, m, db, s in sorted(lines, key=lambda l: l[0] in best):
            on = run in best
            ax.plot([0, xmax], [-db, xmax * s - db], color=COLOR[m], lw=1.6 if on else 0.8,
                    alpha=1 if on else 0.45, zorder=4 if on else 3)
            ax.scatter(db / s, 0, marker=MARKER[m], s=16 if on else 8, color=COLOR[m], edgecolor="white", lw=0.4, zorder=5)
            if on:
                ax.annotate(run, xy=(xmax, xmax * s - db), xytext=(3, 0), textcoords="offset points",
                            fontsize=7, color=COLOR[m], va="center", annotation_clip=False)
        ax.scatter(n_x, y_x, s=60, facecolor="none", edgecolor=INK, lw=1.1, zorder=6)
        ax.annotate(f"{n_x:,.0f}", xy=(n_x, y_x), xytext=(0, -11), textcoords="offset points", ha="center",
                    fontsize=7, color=INK)
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    for ax in axes[1]:
        ax.set_xlabel("queries that reach the partition")
    for ax in axes[:, 0]:
        ax.set_ylabel("net saving per partition (ms)")
    fig.legend(handles=[Line2D([], [], color=COLOR["cc"], lw=1.6, label="Claude Code winner"),
                        Line2D([], [], color=COLOR["sh"], lw=1.6, label="ShinkaEvolve winner"),
                        Line2D([], [], ls="", marker="o", color="none", markeredgecolor=INK, ms=7, label="crossover")],
               loc="outside upper center", ncol=3, handletextpad=0.4, columnspacing=1.2)
    return fig


FIGURES = {
    "scores": ("fig5-1-scores.pdf", lambda ws, a: scores(ws, a.width)),
    "fitness-vs-test": ("fig5-2-fitness-vs-test.pdf", lambda ws, a: fitness_vs_test(ws, a.width)),
    "query-types": ("fig5-3-query-types.pdf", lambda ws, a: query_types(ws, a.width, a.cells)),
    "progress": ("fig5-4-progress.pdf", lambda ws, a: progress(a.width)),
    "budget": ("fig5-5-budget.pdf", lambda ws, a: budget(a.width)),
    "transfer": ("fig5-6-transfer.pdf", lambda ws, a: transfer(ws, a.width)),
    "candidates": ("fig6-1-candidates.pdf", lambda ws, a: candidates(a.width)),
    "distinct-ngrams": ("fig6-1-distinct-ngrams.pdf", lambda ws, a: distinct_ngrams(a.width)),
    "shared-size": ("fig6-2-shared-size.pdf", lambda ws, a: program_scatter(
        a.width, "shared_kb", "shared summary (KB, logarithmic)", [0.1, 1, 10, 100, 1000])),
    "cpu": ("fig6-3-cpu.pdf", lambda ws, a: cpu_use(a.width)),
    "speedup": ("fig6-4-speedup.pdf", lambda ws, a: speedup(a.width)),
    "build-time": ("fig6-5-build-time.pdf", lambda ws, a: program_scatter(
        a.width, "build_ms", "build CPU per partition (ms, logarithmic)", [10, 30, 100, 300, 1000])),
    "check-time": ("figA-1-check-time.pdf", lambda ws, a: program_scatter(
        a.width, "check_us", "CPU per check (µs, logarithmic)", [1, 3, 10, 30])),
    "net-saving": ("fig6-6-net-saving.pdf", lambda ws, a: net_saving(ws, a.width, "object storage")),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--textwidth", type=float, default=15.0, help="printed width in cm (\\the\\textwidth)")
    p.add_argument("--cells", choices=("best", "mean"), default="best",
                   help="Figure 5.3: the highest-fitness winner per method, or the mean of three")
    p.add_argument("--only", choices=list(FIGURES), action="append")
    p.add_argument("--no-usetex", action="store_true", help="matplotlib's own text even if pdflatex is installed")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    a.width = a.textwidth * CM
    style(usetex=not a.no_usetex and shutil.which("pdflatex") is not None)
    ws = winners()
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.only or FIGURES:
        file, draw = FIGURES[name]
        fig = draw(ws, a)
        tmp = a.out / f".{file}.tmp"
        fig.savefig(tmp, format="pdf")
        tmp.rename(a.out / file)
        plt.close(fig)
        print(a.out / file)


if __name__ == "__main__":
    main()
