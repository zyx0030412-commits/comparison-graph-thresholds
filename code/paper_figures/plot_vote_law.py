"""Figure 8: vote-law test at a fixed graph (separability-width CDFs and risk curves).

Reads the extracted archive. From its root run:
    python code/paper_figures/plot_vote_law.py --output hard_onset.pdf
"""
import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "vote_distributions" / "results"
CONDITIONS = ("order", "fair", "cycle_rich")
LABELS = (r"Total orders ($\rho=0$)", r"Independent votes ($\rho=1/4$)", r"Cycle-rich ($\rho=3/4$)")


def rows(name):
    with open(RESULTS / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("hard_onset.pdf"))
    args = parser.parse_args()
    with TemporaryDirectory() as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        import numpy as np
        plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
        fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.75))
        fig.subplots_adjust(left=.075, right=.99, top=.88, bottom=.33, wspace=.42)
        colors = ["#006882", "#c15215", "#654398"]
        legends = []
        cdf, risk = rows("onset_cdf.csv"), rows("risk_curves.csv")
        for condition, color, label in zip(CONDITIONS, colors, LABELS):
            obs = [r for r in cdf if r["condition"] == condition]
            d = [int(r["d"]) for r in obs]
            axes[0].step(d, [float(r["forecast"]) for r in obs], where="post", color=color, lw=1.5)
            axes[0].scatter(d, [float(r["observed"]) for r in obs], s=8, marker="o",
                            facecolors="white", edgecolors=color, linewidths=.85, zorder=3)
            legends.append(Line2D([], [], lw=2, color=color, label=label))
            for ax, lam in zip(axes[1:], (.0001, .01)):
                rl = [r for r in risk if r["condition"] == condition and float(r["ridge"]) == lam]
                grid = [int(r["d"]) for r in rl]
                med = [float(r["median"]) for r in rl]
                ax.plot(grid, med, color=color, lw=1.6)
                j = int(np.argmax(med))
                ax.plot(grid[j], med[j], marker="D", ms=4, color=color)
        for ax, title in zip(axes, ["(a) Separability width", "(b) Ridge  $\\lambda=10^{-4}$", "(c) Ridge  $\\lambda=10^{-2}$"]):
            ax.set_title(title, loc="left", fontweight="bold")
            ax.set_xlabel("Head width  $d$")
            ax.grid(axis="y", alpha=.18)
        axes[0].set_xlim(6, 24.7)
        axes[0].set_xticks([8, 12, 16, 20, 24])
        axes[0].set_ylabel("$P(T\\leq d)$")
        for ax in axes[1:]:
            ax.set_xlim(1, 37)
            ax.set_xticks([2, 10, 18, 26, 36])
            ax.set_ylabel("Null NLL (nats/pair)")
        fig.legend(handles=legends, ncol=3, loc="lower center", bbox_to_anchor=(.5, .075), frameon=False)
        fig.text(.5, .035, "Steps show Crofton forecasts and circles show empirical CDFs. Diamonds mark the maxima of the median risk curves.",
                 ha="center", fontsize=7.5)
        fig.savefig(args.output)
        plt.close(fig)
        print("wrote", args.output)


if __name__ == "__main__":
    main()
