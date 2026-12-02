"""Figure 2: the order cone of a triangle with ordered votes, and its intrinsic volumes.

No data are read. From the archive root run:
    python code/paper_figures/plot_cone.py --output figure_cone.pdf
"""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("figure_cone.pdf"))
    args = parser.parse_args()
    with TemporaryDirectory() as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, FancyArrowPatch, Wedge
        matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 7.5,
                                    "mathtext.fontset": "dejavusans", "pdf.fonttype": 42})
        blue, orange, grey = "#0072B2", "#D55E00", "#555555"
        fig, axes = plt.subplots(1, 3, figsize=(3.25, 1.45), gridspec_kw={"width_ratios": [0.72, 1.18, 1]})
        fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.02, wspace=0.04)

        # (a) the triangle with votes A > B > C (arrows point from winner to loser)
        ax = axes[0]
        ax.set_title("(a) votes", pad=3)
        pos = {"1": (0.5, 0.88), "2": (0.12, 0.25), "3": (0.88, 0.25)}
        for a, b in [("1", "2"), ("2", "3"), ("1", "3")]:
            ax.add_patch(FancyArrowPatch(pos[a], pos[b], arrowstyle="-|>", mutation_scale=8, color=blue, lw=1.0,
                                         shrinkA=9, shrinkB=9))
        for k, (x, y) in pos.items():
            ax.add_patch(Circle((x, y), 0.13, facecolor="white", edgecolor=blue, lw=1.0, zorder=3))
            ax.text(x, y, k, ha="center", va="center", zorder=4)
        ax.text(0.5, -0.05, r"$1\succ 2\succ 3$", ha="center", va="top", color=blue)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.25, 1.05)
        ax.set_aspect("equal")
        ax.set_axis_off()

        R = 1.0
        # (b) the order cone in the plane of centered scores and two random lines
        ax = axes[1]
        ax.set_title("(b) order cone", pad=3)
        ax.add_patch(Wedge((0, 0), R, 30, 90, facecolor=blue, alpha=0.35, edgecolor="none"))
        for ang, lab in [(90, r"$s_1=s_2$"), (30, r"$s_2=s_3$")]:
            t = np.deg2rad(ang)
            ax.plot([0, R * np.cos(t)], [0, R * np.sin(t)], color=blue, lw=1.1)
            ax.text(1.04 * R * np.cos(t) + (0.02 if ang == 30 else 0), 1.04 * R * np.sin(t), lab,
                    ha="left" if ang == 30 else "center", va="bottom" if ang == 90 else "center", fontsize=7.0, color=blue)
        for ang, col, ls in [(65, "#222222", "-"), (150, grey, "--")]:
            t = np.deg2rad(ang)
            ax.plot([-R * np.cos(t), R * np.cos(t)], [-R * np.sin(t), R * np.sin(t)], color=col, lw=0.8, ls=ls)
        ax.set_xlim(-1.0, 1.75)
        ax.set_ylim(-1.0, 1.32)
        ax.set_aspect("equal")
        ax.set_axis_off()

        # (c) where a Gaussian vector projects: interior, a ray, or the apex
        ax = axes[2]
        ax.set_title("(c) intrinsic volumes", pad=3)
        regions = [(30, 90, blue, 0.35, r"$\frac{1}{6}$"), (90, 180, "#56B4E9", 0.30, r"$\frac{1}{4}$"),
                   (300, 390, "#56B4E9", 0.30, r"$\frac{1}{4}$"), (180, 300, orange, 0.22, r"$\frac{1}{3}$")]
        for a0, a1, col, alpha, lab in regions:
            ax.add_patch(Wedge((0, 0), R, a0, a1, facecolor=col, alpha=alpha, edgecolor="white", lw=0.6))
            mid = np.deg2rad((a0 + a1) / 2)
            ax.text(0.6 * R * np.cos(mid), 0.6 * R * np.sin(mid), lab, ha="center", va="center", fontsize=8.5)
        for ang in (30, 90):
            t = np.deg2rad(ang)
            ax.plot([0, R * np.cos(t)], [0, R * np.sin(t)], color=blue, lw=1.1)
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_aspect("equal")
        ax.set_axis_off()
        fig.savefig(args.output)


if __name__ == "__main__":
    main()
