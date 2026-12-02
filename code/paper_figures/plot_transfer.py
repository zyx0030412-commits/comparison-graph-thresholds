"""Plot the multipref family medians on held-out human votes without refitting."""
import csv
import os
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[2]
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=Path("human_transfer.pdf"))
    args=parser.parse_args()
    with (ARCHIVE / "multipref/results/curves.csv").open(encoding="utf-8-sig", newline="") as handle:
        curves = [row for row in csv.DictReader(handle) if row["target"] == "human"]
    plt.rcParams.update({"font.size": 8, "axes.spines.right": False,
                         "axes.spines.top": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 4, sharex=True, sharey=True, figsize=(6.75, 2.12))
    styles = {"low": ("#0072B2", "o", "-"), "high": ("#C95013", "^", "--")}
    legend = []
    for axis, (model, protocol) in zip(axes, (("05", "soft"), ("15", "soft"), ("05", "hard"), ("15", "hard"))):
        for family, (color, marker, line) in styles.items():
            rows = sorted((r for r in curves if (r["model"], r["protocol"], r["family"]) ==
                           (model, protocol, family)), key=lambda r: int(r["d"]))
            if len(rows) != 17:
                raise ValueError((model, protocol, family, len(rows)))
            x = [int(r["d"]) for r in rows]
            y = [float(r["median"]) for r in rows]
            axis.plot(x, y, color=color, ls=line, marker=marker, ms=2.4, lw=1.2)
            peak = y.index(max(y))
            axis.plot(x[peak], y[peak], marker=marker, ms=5, markerfacecolor="white", markeredgecolor=color)
        axis.set_title(f"{'0.5B' if model == '05' else '1.5B'}  /  {protocol}")
        axis.set_xticks([2, 12, 24, 36, 48])
        axis.tick_params(labelsize=7, length=3)
        axis.grid(axis="y", linewidth=.35, alpha=.5)
    for family, (color, marker, line) in styles.items():
        rank = 20 if family == "low" else 24
        legend.append(Line2D([], [], color=color, marker=marker, linestyle=line, ms=4,
                             label=f"{family.capitalize()} rank ($q={rank}$)"))
    fig.legend(handles=legend, loc="upper center", frameon=False, ncol=2, bbox_to_anchor=(.53, 1.015))
    axes[0].set_ylabel("Human-vote NLL\n(nats/pair)")
    fig.supxlabel("Head width $d$", fontsize=8, y=.012)
    fig.subplots_adjust(left=.092, right=.986, top=.72, bottom=.22, wspace=.16)
    fig.savefig(args.output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

if __name__ == "__main__":
    main()
