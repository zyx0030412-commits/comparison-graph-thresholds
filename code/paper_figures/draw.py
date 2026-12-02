"""Draw the ten figures from the packaged measurements."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
FIGURES = [
    ("code/paper_figures/plot_fig1.py", "overview"),
    ("code/paper_figures/plot_cone.py", "cone_body"),
    ("motif_teacher/code/figure.py", "teacher_signal"),
    ("ridge_bound/code/summarize.py", "ridge_scaling"),
    ("mechanism/code/figure.py", "mechanism"),
    ("code/paper_figures/pca_prefix.py", "pca_prefix"),
    ("code/paper_figures/tuned_ridge.py", "tuned_ridge"),
    ("code/paper_figures/plot_vote_law.py", "hard_onset"),
    ("multipref_designs/code/redraw.py", "peak_rank"),
    ("code/paper_figures/plot_transfer.py", "human_transfer"),
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    dest = args.directory.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest) as cache:
        env = dict(os.environ, MPLCONFIGDIR=cache, TMPDIR=cache, TMP=cache, TEMP=cache,
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
        for n,(script,name) in enumerate(FIGURES,1):
            target = dest / (name+".pdf")
            subprocess.run([sys.executable,"-B",str(ROOT/script),"--output",str(target)],
                           cwd=ROOT,env=env,check=True)
            print(f"Figure {n}  {target.name}",flush=True)

if __name__ == "__main__":
    main()
