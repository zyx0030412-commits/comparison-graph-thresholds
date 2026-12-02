"""Conventions shared by the three part. Run from the cone directory."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit, roots_legendre

from fit import fit, geometry, separation

RESULTS = Path("results")
FRESH = np.arange(4, 97, 4)
benchmark = np.array([1,4,8,16,32,64,96,128,160,192,208,224,240,248,264,280,304,352,416,528])
FAMILIES = ["K4", "star", "C3", "C12"]
COPIES = [12,12,96,24]
RIDGES = [1e-4, .01, 1.]
def utc():
    return datetime.now(timezone.utc).isoformat()
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path, data, exclusive=False):
    with Path(path).open("x" if exclusive else "w") as f:
        json.dump(data, f, indent=2, allow_nan=False, default=lambda x: x.tolist())
        f.write("\n")
def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def incidence(n, edges):
    return np.eye(n)[[a for a,b in edges]] - np.eye(n)[[b for a,b in edges]]
def graph(name):
    if name == "K4":
        return incidence(4,list(combinations(range(4),2)))
    if name == "star":
        return incidence(6,[(0,i) for i in range(1,6)])
    n = int(name[1:])
    return incidence(n,[(i,(i+1)%n) for i in range(n)])
def estimate(A,y,lam=0.):
    return fit(geometry(A), y, lam, tol=1e-10)[0]

# Half-normal expectation, using E|Z|/2 analytically. For large scale
# change variables in the exponentially decaying softplus remainder.
nodes, weights = roots_legendre(80)
def integral_nodes(end):
    return (nodes+1)*end/2, weights*end/2
normal_x, normal_w = integral_nodes(12)
large_x, large_w = integral_nodes(40)
normal_density = np.sqrt(2/np.pi)*np.exp(-normal_x**2/2)
stein_bt = np.dot(normal_w*normal_density, expit(normal_x)*expit(-normal_x))
def risk(w, aligned=False):
    scale = np.sqrt(2.)*np.linalg.norm(w)
    if scale <= 3:
        rem = (normal_w*normal_density) @ np.logaddexp(0.,-scale*normal_x)
    else:
        den = np.sqrt(2/np.pi)*np.exp(-.5*(large_x/scale)**2)/scale
        rem = (large_w*den) @ np.logaddexp(0.,-large_x)
    cross = np.sqrt(2)*w[0]*stein_bt if aligned else 0.
    return float(scale/np.sqrt(2*np.pi) + rem - cross)

