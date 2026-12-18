"""Figure 8: tuned test loss of C12 minus 4C3 against the teacher dimension k.

Reads standard_errors/results/teacher_sweep_best_width_se.csv and plots exact teacher
probabilities (V = inf) and 128 votes per pair (V = 128), with error bars of one
bootstrap standard error over the eight training sets.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "standard_errors" / "results" / "teacher_sweep_best_width_se.csv"
Q_LOW, Q_HIGH = 192, 264


def load(path, vote_key):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["first"] == "C12" and r["second"] == "4C3" and r["protocol"] == vote_key]
    rows.sort(key=lambda r: int(r["k"]))
    k = np.array([int(r["k"]) for r in rows], float)
    y, se = (np.array([float(r[c]) for r in rows]) * 1e3 for c in ("delta", "se"))
    return k, y, se


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--output", type=Path, default=Path("teacher_sweep.pdf"))
    args = ap.parse_args()

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(4.3, 2.05))

    ax.axvspan(Q_LOW, Q_HIGH, color="#eef2f6", lw=0, zorder=0)
    for q in (Q_LOW, Q_HIGH):
        ax.axvline(q, color="#9aa5b1", ls=(0, (2, 2)), lw=0.6, zorder=1)
    ax.axhline(0, color="#8c8c8c", lw=0.6, zorder=1)
    tr = ax.get_xaxis_transform()
    ax.text(Q_LOW, 1.02, r"$q(4C_3)=192$", transform=tr, ha="center", va="bottom",
            fontsize=7, color="#52606d")
    ax.text(Q_HIGH, 1.02, r"$q(C_{12})=264$", transform=tr, ha="center", va="bottom",
            fontsize=7, color="#52606d")

    series = (("Vinf", "exact probabilities", "#1f4e79", "o", "-", True, -2.2),
              ("V128", "128 votes per pair", "#c25b12", "s", (0, (3, 1.5)), False, 2.2))
    for key, label, color, marker, ls, filled, dx in series:
        k, y, err = load(args.data, key)
        ax.errorbar(k + dx, y, yerr=err, color=color, ls=ls, lw=0.9, marker=marker,
                    ms=3.2, mfc=color if filled else "white", mec=color, mew=0.8,
                    elinewidth=0.6, capsize=1.5, capthick=0.6, label=label,
                    zorder=3 if filled else 2)

    ax.set_xlim(116, 396)
    ax.set_xticks([128, 192, 264, 320, 384])
    ax.set_ylim(-18, 4)
    ax.set_yticks([-15, -10, -5, 0])
    ax.set_xlabel(r"teacher dimension $k$")
    ax.set_ylabel(r"$C_{12}-4C_3$ test loss" + "\n" + r"($10^{-3}$ nats/pair)")
    ax.legend(loc="lower right", handlelength=2.2, borderaxespad=0.2)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.88, bottom=0.2)
    fig.savefig(args.output, metadata={"Author": "", "Title": "", "Creator": "",
                                        "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
