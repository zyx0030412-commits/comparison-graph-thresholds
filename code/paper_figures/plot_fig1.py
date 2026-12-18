"""Figure 1: (a) the two designs on one prompt; (b) rewiring moves the soft-label
peak to the graph rank; (c) at a fixed graph, the vote law moves the single-vote
separability width.

Reads the extracted archive. From its root run:
    python code/paper_figures/plot_fig1.py --output figure1.pdf
"""
import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
TEXT = ROOT / "frozen_benchmark" / "results" / "loss_curves.csv"
ONSET = ROOT / "vote_distributions" / "results" / "onset_cdf.csv"

GRAPHS = (("4C3", r"four triangles per prompt, $q=192$", "#0072B2", "o", "-", 192),
          ("C12", r"one 12-cycle per prompt, $q=264$", "#D55E00", "s", "--", 264))
CONDITIONS = (("order", "total orders", "#0072B2", 15),
        ("fair", "independent", "#009E73", 17),
        ("cycle_rich", "cycle-rich", "#D55E00", 22))


import math


def _ring(cx, cy, r, k, phase=math.pi / 2):
    return [(cx + r * math.cos(phase + 2 * math.pi * i / k), cy + r * math.sin(phase + 2 * math.pi * i / k)) for i in range(k)]


def schematic(ax, top, low, unit_in, fs):
    """Twelve responses of one prompt: four triangles (top) and one 12-cycle (bottom).
    Equal data units on both axes; `top` is the panel height, `low` the top of the
    tick-label row (where the cycle label sits), both in data units; `unit_in` is
    one data unit in inches and `fs` the label font size."""
    c1, c2 = "#0072B2", "#D55E00"
    ax.set_xlim(0, 4); ax.set_ylim(0, top); ax.axis("off")
    r, gl = 0.95, 0.24
    hl = 0.85 * fs / 72 / unit_in
    yc = low + gl + r
    yt = (top - 0.21 + gl + hl + yc + r) / 2
    for j in range(4):
        pts = _ring(0.5 + j, yt, 0.42, 3)
        for i in range(3):
            (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % 3]
            ax.plot([x0, x1], [y0, y1], color=c1, lw=1.2, zorder=1, clip_on=False)
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=16, color="white", edgecolor=c1, lw=0.9, zorder=2, clip_on=False)
    ax.text(2.0, yt - 0.21 - gl, "four triangles: rank 8", ha="center", va="top", fontsize=fs, color=c1)
    pts = _ring(2.0, yc, r, 12)
    for i in range(12):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % 12]
        ax.plot([x0, x1], [y0, y1], color=c2, lw=1.2, zorder=1, clip_on=False)
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=16, color="white", edgecolor=c2, lw=0.9, zorder=2, clip_on=False)


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("figure1.pdf"))
    args = parser.parse_args()
    text, onset = rows(TEXT), rows(ONSET)
    with TemporaryDirectory() as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        matplotlib.rcParams.update({
            "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5,
            "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.3,
            "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
            "axes.linewidth": 0.7, "lines.linewidth": 1.5, "lines.markersize": 3.6,
            "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
        })
        fig, (s0, a, b) = plt.subplots(1, 3, figsize=(8.3, 2.4), layout="constrained",
                                       gridspec_kw={"width_ratios": [0.52, 1.25, 1]})
        fig.get_layout_engine().set(wspace=0.05, w_pad=0.08)
        for graph, label, color, marker, ls, q in GRAPHS:
            pts = sorted((int(r["d"]), float(r["median"])) for r in text
                         if r["view"] == "raw" and r["graph"] == graph and r["protocol"] == "smooth"
                         and float(r["ridge"]) == 0.0 and r["split"] == "same_new")
            a.plot([d for d, _ in pts], [v for _, v in pts], color=color, marker=marker, ls=ls, label=label)
            a.axvline(q, ymax=0.68, color=color, ls=":", lw=1.1, alpha=0.9)
        a.set_yscale("log")
        a.set_ylim(0.4, 200)
        a.set_xticks((0, 96, 192, 264, 352, 528))
        a.set_xlim(0, 540)
        a.set_xlabel(r"head width $d$")
        a.set_ylabel("test log loss (nats/pair)")
        a.set_title("(b) Soft labels: loss peaks at the graph rank $q$", loc="left")
        a.legend(loc="upper left", borderaxespad=0.1)
        for condition, label, color, median in CONDITIONS:
            pts = sorted((int(r["d"]), float(r["forecast"]), float(r["observed"])) for r in onset if r["condition"] == condition and int(r["d"]) >= 1)
            b.plot([d for d, _, _ in pts], [f for _, f, _ in pts], color=color, ls="-", lw=1.4, label=f"{label} ({median})")
            b.plot([d for d, _, _ in pts], [o for _, _, o in pts], color=color, ls="none", marker="o",
                   ms=3.4, mfc="white", mew=1.0)
        b.axvline(24, color="#555555", ls=":", lw=1.1)
        b.text(23.4, 0.06, r"$q=24$", ha="right", fontsize=8.3, color="#555555")
        b.set_xlim(0, 25)
        b.set_ylim(0, 1.02)
        b.set_xlabel(r"head width $d$")
        b.set_ylabel(r"$\Pr(T\leq d)$")
        b.set_title("(c) Hard labels: distribution of $T$", loc="left")
        b.legend(loc="upper left", handlelength=1.2, title="votes (median $T$)", title_fontsize=8.3,
                 alignment="left", borderaxespad=0.1)
        fig.canvas.draw()
        fig.set_layout_engine("none")
        inv = fig.transFigure.inverted()
        ylab = inv.transform(a.xaxis.label.get_window_extent().get_points())
        box = s0.get_position()
        pb = a.get_position()
        s0.set_position([box.x0, pb.y0, box.width, pb.height])
        unit_in = box.width * fig.get_figwidth() / 4
        top = pb.height * fig.get_figheight() / unit_in
        tick = a.get_xticklabels()[0]
        ytk = inv.transform(tick.get_window_extent().get_points())
        fs = tick.get_fontsize()
        schematic(s0, top, (ytk[1][1] - pb.y0) / pb.height * top, unit_in, fs)
        fig.text((box.x0 + box.x1) / 2, ytk[1][1], "one 12-cycle: rank 11", ha="center", va="top",
                 fontsize=fs, color="#D55E00")
        ytit = inv.transform(a.title.get_window_extent().get_points())
        fig.text(box.x0, ytit[0][1] - 1.2 / (72 * fig.get_figheight()), "(a) One prompt", ha="left", va="bottom", fontsize=9.5)
        fig.savefig(args.output, metadata={"CreationDate": None, "ModDate": None})
        print("wrote", args.output)


if __name__ == "__main__":
    main()
