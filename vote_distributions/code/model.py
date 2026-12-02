"""Registered graph, analytic Crofton forecast and data paths. No fit or data loader."""
from datetime import datetime, timezone
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
BLOCKS = 12
RANK, EDGES = 24, 36
GRID = list(range(2, 37, 2))
CONDITIONS = ["cal_3of8", "cal_half", "cal_5of8", "order", "fair", "cycle_rich"]
PROB = [Q(3,8), Q(1,2), Q(5,8), Q(0), Q(1,4), Q(3,4)]

def utc():
    return datetime.now(timezone.utc).isoformat()

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def create(path, content):
    with path.open("w", encoding="utf8") as f:
        json.dump(content, f, indent=2, allow_nan=False)
        f.write("\n")

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def progress(msg):
    with (ROOT/"status.md").open("a", encoding="utf8") as f:
        f.write(f"- {utc()} · {msg}\n")
    print(msg, flush=True)

def forecast(p, blocks=BLOCKS):
    component = [p+(1-p)/3, (1-p)/2, (1-p)/6]
    joint = [Q(1)]
    for _ in range(blocks):
        joint = np.convolve(joint, component).tolist()
    q = 2*blocks
    cdf = [Q(0)] + [2*sum(joint[q-d+1::2]) for d in range(1, q+1)]
    assert all(a <= b for a,b in zip(cdf,cdf[1:])) and cdf[-1] == 1-p**blocks
    median = next((d for d,v in enumerate(cdf) if v >= Q(1,2)), None)
    return dict(p=float(p), cdf=list(map(float,cdf)), infinity=float(p**blocks),
                lower_median=median, weak_peak=min(GRID,key=lambda d:abs(d-median)) if median is not None else None)

