import csv
import gzip
import json
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/"prism/code"))
sys.path.insert(0,str(ROOT/"code/original"))
from heads import GRID, MODES, near, error
from common import obj, put

ARCH = ROOT.parent / "prism/results"
OUT = ROOT / "results"
CONDITIONS = ("H", "S")
LAM = np.array([.0001, .001, .01, .1, 1., 10., 100., 1000.])
SEEDS = (81011, 81012)
METHODS = ("rank", "stable", "old", "pair", "node", "sep")

def parallel(fn, items):
    import multiprocessing
    if "fork" not in multiprocessing.get_all_start_methods():
        return list(map(fn, items))
    with get_context("fork").Pool(8) as pool:
        return list(pool.imap(fn, items))

def write_rows(path, rows):
    first = next(iter(rows))
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, list(first))
        wr.writeheader()
        wr.writerows(rows)

def scaled(x, c):
    return near(c*x) if x is not None else None

def scale(xs, peaks):
    return float(min((np.median([error(scaled(x,c),p) for x,p in zip(xs,peaks)]),
                      abs(c-1), c) for c in np.arange(10,81)/40)[2])

def index(n):
    return np.random.default_rng(81031).integers(n,size=(5000,n))

def interval(x, stat=np.mean):
    x=np.asarray(x)
    return [float(stat(x)),*np.quantile(stat(x[index(len(x))],axis=1),[.025,.975]).tolist()]

