"""Block-bootstrap standard errors for MT-Bench (Appendix H).

Runs mtbench/code/analyze.py with the same 5,000 block resamples, but every percentile interval
(2.5%, 97.5%) is replaced by the standard deviation of the resampled statistic, so the `*_lo` and `*_hi`
columns of the output hold standard errors. Outputs go to the directory given on the command line.
Usage (from mtbench/code): python ../../standard_errors/code/se_mtbench.py <output dir>
"""
import sys, csv, json, types
from pathlib import Path
import numpy as _np
import analyze as A
OUT = Path(sys.argv[1])

class _NP(types.ModuleType):
    def __getattr__(self, k): return getattr(_np, k)
    def percentile(self, a, q, *args, **kw):
        if q in (2.5, 97.5): return _np.std(_np.asarray(a, float), ddof=1)
        return _np.percentile(a, q, *args, **kw)

def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def put(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=1, default=float))

A.np = _NP("np"); A.write_csv = write_csv; A.put = put
A.main()
