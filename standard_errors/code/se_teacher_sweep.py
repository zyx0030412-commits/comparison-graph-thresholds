"""Bootstrap standard errors for the tuned-ridge graph comparison and the teacher sweep (Appendix F.5).

Runs the paired bootstrap of tuned_ridge_graph/code/summary.py unchanged (same draws), but reports the
standard deviation of the bootstrap draws instead of the 2.5% and 97.5% quantiles: in the output files
the columns `lo` and `hi` both hold the standard error. Needs the per-block risk files of the study.
Usage: WS=<study workspace> ROOT=<root> python se_teacher_sweep.py <output dir>
"""
import sys, os, csv
from pathlib import Path
sys.path.insert(0, os.path.join(os.environ["WS"], "code"))
import numpy as np
import summary as S
OUT = Path(sys.argv[1])

def stats(a):
    sd = float(np.std(a, ddof=1))
    return sd, sd

def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

S.stats = stats; S.write_csv = write_csv
S.main()
