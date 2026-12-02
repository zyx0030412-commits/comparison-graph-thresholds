"""Figure 1: (a) rewiring moves the soft-label peak to the graph rank;
(b) at a fixed graph, the vote law moves the single-vote separability width.

Reads the extracted archive. From its root run:
    python code/paper_figures/plot_fig1.py --output figure1.pdf
"""
import argparse
import math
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
        fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.35), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.25, 1]})
        for graph, label, color, marker, ls, q in GRAPHS:
            pts = sorted((int(r["d"]), float(r["median"])) for r in text
                         if r["view"] == "raw" and r["graph"] == graph and r["protocol"] == "smooth"
                         and float(r["ridge"]) == 0.0 and r["split"] == "same_new")
            a.plot([d for d, _ in pts], [v for _, v in pts], color=color, marker=marker, ls=ls, label=label)
            a.axvline(q, ymax=0.68, color=color, ls=":", lw=1.1, alpha=0.9)
        a.axhline(math.log(2), color="#666666", ls=(0, (4, 2)), lw=0.9)
        a.text(538, 0.655, r"constant prediction, $\log 2$", ha="right", va="top", fontsize=7.3, color="#555555")
        a.set_yscale("log")
        a.set_ylim(0.4, 200)
        a.set_xticks((0, 96, 192, 264, 352, 528))
        a.set_xlim(0, 540)
        a.set_xlabel(r"head width $d$")
        a.set_ylabel("held-out log loss (nats/pair)")
        a.set_title("(a) Soft labels: loss peaks at the graph rank $q$", loc="left")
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
        b.set_title("(b) Single votes: distribution of $T$", loc="left")
        b.legend(loc="upper left", handlelength=1.2, title="vote distribution (median $T$)", title_fontsize=8.3,
                 alignment="left", borderaxespad=0.1)
        fig.savefig(args.output, metadata={"CreationDate": None, "ModDate": None})
        print("wrote", args.output)


if __name__ == "__main__":
    main()
