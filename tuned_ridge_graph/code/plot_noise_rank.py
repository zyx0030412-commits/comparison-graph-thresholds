"""Figure noise_rank.pdf: paired best-grid contrast Delta_V vs votes per edge V."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    here = Path(__file__).resolve().parent.parent / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=here)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    with (args.results / "comparisons.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    def lookup(k, first, second, proto):
        return next(
            r for r in rows
            if r["arm"] == "PCA" and int(r["k"]) == k
            and r["first"] == first and r["second"] == second
            and r["protocol"] == proto
        )

    prots = ["V1", "V8", "V32", "V128", "V512", "Vinf"]
    # Log2 coordinates for finite V: 0, 3, 5, 7, 9; spaced coordinate for inf at 11.5
    xs_base = np.array([0.0, 3.0, 5.0, 7.0, 9.0, 11.5])
    xlabels = ["1", "8", "32", "128", "512", r"$\infty$"]

    plt.rcParams.update({
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.linewidth": 0.7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
    })

    fig, ax = plt.subplots(figsize=(5.3, 3.35), layout="constrained")

    series = [
        (224, "C12", "4C3", -0.14, "#175674", "o", "k=224: C12 − 4C3 (primary)"),
        (128, "C12", "4C3", 0.0, "#c85a32", "s", "k=128: C12 − 4C3 (control)"),
        (224, "2C6", "C3C9", 0.14, "#5c8a4d", "^", "k=224: 2C6 − (C3+C9) (equal rank)"),
    ]

    for k, f1, f2, dx, color, marker, label in series:
        xs = xs_base + dx
        ys, los, his = [], [], []
        for p in prots:
            r = lookup(k, f1, f2, p)
            ys.append(1000.0 * float(r["delta"]))
            los.append(1000.0 * float(r["lo"]))
            his.append(1000.0 * float(r["hi"]))
        ys, los, his = np.array(ys), np.array(los), np.array(his)
        # Connect finite V with solid line, dashed segment to inf
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=1.2, alpha=0.85, zorder=2)
        ax.plot(xs[-2:], ys[-2:], color=color, linewidth=1.0, linestyle=":", alpha=0.75, zorder=2)
        ax.vlines(xs, los, his, color=color, linewidth=1.2, zorder=3)
        ax.hlines(los, xs - 0.11, xs + 0.11, color=color, linewidth=1.0, zorder=3)
        ax.hlines(his, xs - 0.11, xs + 0.11, color=color, linewidth=1.0, zorder=3)
        ax.plot(xs, ys, marker=marker, markersize=4.6, linestyle="none", color=color, label=label, zorder=4)

    ax.axhline(0.0, color=".30", linewidth=0.8, dashes=(3, 2), zorder=1)
    # Subtle axis break visual cue between 512 and inf
    ax.axvline(10.25, color=".82", linewidth=0.8, linestyle="--", zorder=1)

    ax.set_xticks(xs_base)
    ax.set_xticklabels(xlabels)
    ax.set_xlim(-0.7, 12.2)
    ax.set_xlabel("Votes per comparison edge V (log scale; exact probability at right)")
    ax.set_ylabel(r"Best-grid $\Delta$NLL ($10^{-3}$ nats/pair)")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(axis="y", color=".92", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=1.2,
        borderaxespad=0.0,
        fontsize=7.8,
    )

    out_path = args.output or (args.results / "noise_rank.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved figure to {out_path}", flush=True)


if __name__ == "__main__":
    main()
