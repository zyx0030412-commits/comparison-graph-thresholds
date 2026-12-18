"""Frozen design and numerical routines shared by calibration and blind evaluation (earlier study)."""
from pathlib import Path
from datetime import datetime, timezone
import os
import hashlib
import json
import sys
import numpy as np
from scipy.linalg import svd as scipy_svd
from scipy.special import expit

WS = Path(os.environ["WS"])
B = Path(os.environ["ROOT"]) / "B"
sys.path.insert(0, str(B / "code"))
from design import edges as cycle_edges, FAMILIES as CYCLES, NEW, CAL_ALL, GRID as PILOT_GRID
from fit import geometry, fit
from outcome import labels as pilot_labels
from evaluate import samples

FAMILIES = list(CYCLES)  # ["4C3", "C12", "2C6", "C3C9"]
GRID0 = sorted(set(PILOT_GRID) | {128, 191, 193, 224, 228, 239, 241, 263, 265, 448})  # original 28-width grid
GRID = sorted(set(GRID0) | {176, 288, 320, 384})
ARMS = ["PCA"]
TMAX = 448  # teacher prefix length kept at the original 448 (signs, coef, PCA basis)
LAM = [0.0] + [10.0 ** i for i in range(-6, 2)]
KS = [128, 160, 176, 192, 208, 224, 240, 264, 288, 320, 384]
NOISE_PROTS = ["V1", "V8", "V32", "V128", "V512", "Vinf"]
PROT = [*NOISE_PROTS, "smooth"]
Q = {"4C3": 192, "C12": 264, "2C6": 240, "C3C9": 240}
PHASH = "48656b7ce48fd0f0c8623170000d22e15017e310308bbf49cd740507d00dd712"
assert hashlib.sha256((WS / "prereg.md").read_bytes()).hexdigest() == PHASH
DATA = WS / "data"
RES = WS / "results"


def utc():
    return datetime.now(timezone.utc).isoformat()


def dump(path, obj, exclusive=False):
    with path.open("x" if exclusive else "w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def edges(family):
    return cycle_edges(family)


def ordered_edges(idx, seed, family):
    order = np.load(B / "data/design/order.npy", mmap_mode="r")[seed, idx]
    a, b = edges(family)
    return order[:, a], order[:, b]


def labels(seed, idx, teacher, aa, bb):
    """Generate nested V-vote labels matching earlier study on draws 1-8 and extending to 9-512."""
    logits = teacher[idx[:, None], aa] - teacher[idx[:, None], bb]
    p = expit(logits)
    assert p.shape == (24, 12) and len(idx) == 24
    first = int(idx[0])
    u8 = np.random.Generator(np.random.PCG64([83100 + seed, first, 24])).random((24, 12, 8))
    u_ext = np.random.Generator(np.random.PCG64([83100 + seed, first, 24, 53])).random((24, 12, 504))
    u512 = np.concatenate([u8, u_ext], axis=2)
    votes = u512 < p[:, :, None]
    hard = votes[:, :, 0]
    return {
        "V1": hard.astype(float).ravel(),
        "V8": votes[:, :, :8].mean(axis=2).ravel(),
        "V32": votes[:, :, :32].mean(axis=2).ravel(),
        "V128": votes[:, :, :128].mean(axis=2).ravel(),
        "V512": votes[:, :, :512].mean(axis=2).ravel(),
        "Vinf": p.ravel(),
        "smooth": (0.2 + 0.6 * hard).ravel(),
    }


def diff(Z, idx, a, b):
    return Z[idx[:, None], a] - Z[idx[:, None], b]


def eval_features(Z, ids):
    return diff(Z, ids, *NEW.T)


def score(X, w, prob):
    z = X @ w
    return (np.logaddexp(0.0, z) - prob * z).mean(axis=1)


def safe_geometry(A):
    """Exact earlier study geometry(A), falling back to LAPACK gesvd only if dgesdd fails to converge."""
    try:
        return geometry(A)
    except np.linalg.LinAlgError:
        u, s, vt = scipy_svd(A, full_matrices=False, lapack_driver="gesvd")
        keep = s > s[0] * 1e-12
        return u[:, keep], s[keep], vt[keep]


def stable_fit(g, y, lam, start=None):
    w, obj, _, c = fit(g, y, lam, tol=1e-9, start=start)
    w, refined, grad, c = fit(g, y, lam, tol=1e-10, limit=160, start=c)
    if grad >= 1e-7 or abs(refined - obj) >= 1e-7:
        raise ArithmeticError("Newton objective or gradient failed stability check")
    return w, c


def get_shards(cal):
    paths = sorted((B / "data/rollouts").glob("*.npy"))
    assert len(paths) == 384 and all(int(p.name.split("_")[0]) == i for i, p in enumerate(paths))
    x = np.stack([np.load(p) for p in (paths[:96] if cal else paths)]).astype(float)
    assert x.shape == (96 if cal else 384, 16, 896) and np.isfinite(x).all()
    return x


def transform(x, t):
    x = (x - t["center"]) / t["rms"]
    pca = x @ t["basis"][:, :max(GRID)]
    raw = x[:, :, t["raw_order"][:max(GRID)]]
    scores = np.stack([pca[:, :, :k] @ t["coef"][:k] / np.sqrt(k) / t["margin_sd"][i] for i, k in enumerate(KS)])
    return pca, raw, scores


def prep(cal):
    x = get_shards(cal)
    if cal:
        xc = x.reshape(-1, 896)
        center = xc.mean(0)
        xc = xc - center
        rms = np.sqrt(np.mean(xc ** 2))
        xc /= rms
        cov = xc.T @ xc / len(xc)
        e, v = np.linalg.eigh(cov)
        e, v = e[::-1], v[:, ::-1]
        v = v * np.sign(v[np.abs(v).argmax(axis=0), np.arange(v.shape[1])])
        order = np.argsort(-cov.diagonal(), kind="stable")
        signs = np.random.default_rng(20261127).choice([-1.0, 1.0], TMAX)
        coef = signs / np.sqrt(e[:TMAX])
        pc = (xc @ v[:, :TMAX]).reshape(96, 16, TMAX)
        sig = np.stack([pc[:, :, :k] @ coef[:k] / np.sqrt(k) for k in KS])
        sd = (sig[:, :, CAL_ALL[:, 0]] - sig[:, :, CAL_ALL[:, 1]]).std(axis=(1, 2))
        assert np.array_equal(signs[:64], np.random.default_rng(20261127).choice([-1.0, 1.0], 64))
        assert np.all(np.diff(e) <= 0) and np.all(np.diff(np.diag(cov)[order]) <= 0)
        assert np.max(abs(v.T @ v - np.eye(896))) < 1e-11
        assert np.max(abs(np.var(pc.reshape(-1, TMAX), 0) - e[:TMAX])) < 1e-10
        np.savez(DATA / "transform.npz", center=center, rms=rms, basis=v, raw_order=order, coef=coef, margin_sd=sd, eig=e)
    with np.load(DATA / "transform.npz") as t:
        p, r, scores = transform(x, t)
    key = "cal" if cal else "all"
    for tag, z in (("PCA", p), ("Raw", r), ("scores", scores)):
        if not cal:
            cz = np.load(DATA / f"cal_{tag}.npy", mmap_mode="r")
            assert np.max(abs((z[:, :96] if tag == "scores" else z[:96]) - cz)) < 1e-10
        np.save(DATA / f"{key}_{tag}.npy", np.ascontiguousarray(z))
