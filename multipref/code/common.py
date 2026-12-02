import os
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import unicodedata
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'
R = Path('results')
benchmark = Path(__file__).resolve().parents[2] / "frozen_benchmark"
GRID = np.array([2,4,6,8,10,12,14,16,18,20,22,24,26,28,32,40,48])
def utc():
    return datetime.now(timezone.utc).isoformat()
def norm(x):
    return ' '.join(unicodedata.normalize('NFKC', x).split())
def key(x):
    return hashlib.sha256(x.encode()).hexdigest()
def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
def read(p):
    return json.loads(Path(p).read_text())
def put(p, obj, exclusive=False):
    def native(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        raise TypeError(type(x).__name__)
    with Path(p).open('x' if exclusive else 'w') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,default=native,allow_nan=False)
        f.write('\n')
def rng_edge(seed, p, i, j):
    return np.random.default_rng([83100+seed,int(p[:8],16),int(p[8:16],16),i,j])

