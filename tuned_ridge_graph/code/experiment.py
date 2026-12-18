"""Calibrate global ridge on prompts 0-95 or run locked blind test evaluation on prompts 288-383."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
from scipy.linalg import null_space
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from common import *


def finite_mle(u, y, aa, bb):
    """Within SCCs all feasible recession logits vanish. Remaining signed logits are nonnegative."""
    n = len(aa)
    a = (aa + 12 * np.arange(n)[:, None]).ravel()
    b = (bb + 12 * np.arange(n)[:, None]).ravel()
    i = np.r_[a[y > 0], b[y < 1]]
    j = np.r_[b[y > 0], a[y < 1]]
    graph = csr_matrix((np.ones(len(i)), (i, j)), shape=(12 * n, 12 * n))
    _, comp = connected_components(graph, connection="strong")
    eq = comp[a] == comp[b]
    if eq.all():
        return True
    D = u[~eq] * np.sign(y[~eq, None] - 0.5)
    if eq.any():
        D = D @ null_space(u[eq], rcond=1e-11)
    if D.shape[1] == 0:
        return True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        options = dict(threads=1, primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9)
        for method in ["highs", "highs-ipm"]:
            out = linprog(
                np.zeros(D.shape[1]),
                A_ub=-D,
                b_ub=np.zeros(len(D)),
                A_eq=D.sum(0)[None, :],
                b_eq=[1.0],
                bounds=(None, None),
                method=method,
                options=options,
            )
            if out.status in [0, 2]:
                return out.status == 2
    raise ArithmeticError(out.message)


def worker(job):
    cal, blk, seed, family, arm = job
    phase = "cal" if cal else "blind"
    path = DATA / f"{phase}_{blk}_{seed}_{family}_{arm}.npz"
    if path.exists():
        return
    key = "cal" if cal else "all"
    idx = np.arange(blk * 24, blk * 24 + 24) + (0 if cal else 96)
    ext = np.setdiff1d(np.arange(96), idx) if cal else np.arange(288, 384)
    aa, bb = ordered_edges(idx, seed, family)
    lock = None if cal else json.loads((RES / "selection_lock.json").read_text())
    scales = json.loads((RES / "scale_lock.json").read_text())["chosen"]
    teacher = np.load(DATA / f"{key}_scores.npy", mmap_mode="r") * np.array([v["scale"] for v in scales])[:, None, None]
    Z = np.load(DATA / f"{key}_{arm}.npy", mmap_mode="r")
    X = eval_features(Z, ext)
    p = np.stack([expit(eval_features(t, ext)) for t in teacher])
    A = diff(Z, idx, aa, bb).reshape(-1, Z.shape[-1])
    classes = [labels(seed, idx, t, aa, bb) for t in teacher]

    if cal:
        ridge = np.full((len(KS), len(PROT), len(GRID), len(LAM)), np.nan)
    else:
        risk = np.full((len(KS), len(PROT), len(GRID), len(ext)), np.nan)
        oracle = np.full((len(KS), len(ext)), np.nan)
        bayes = np.stack([score(eval_features(t, ext)[:, :, None], np.ones(1), pr) for t, pr in zip(teacher, p)])

    gs = [safe_geometry(A[:, :d]) for d in GRID]
    ranks = [len(g[1]) for g in gs]
    assert np.array_equal(ranks, np.minimum(GRID, Q[family]))

    for j, (d, g) in enumerate(zip(GRID, gs)):
        test = X[:, :, :d]
        if not cal and arm == "PCA" and d in KS:
            ki = KS.index(d)
            w, _ = stable_fit(g, classes[ki]["Vinf"], scales[ki]["oracle_lambda"])
            oracle[ki] = score(test, w, p[ki])
        for ki in range(len(KS)):
            for pi, pname in enumerate(PROT):
                y = classes[ki][pname]
                has_bd = bool(np.any((y == 0) | (y == 1)))
                if cal:
                    start = None
                    for l in range(len(LAM) - 1, -1, -1):
                        if l == 0 and has_bd and not finite_mle(g[0], y, aa, bb):
                            continue
                        w, start = stable_fit(g, y, LAM[l], start)
                        ridge[ki, pi, j, l] = score(test, w, p[ki]).mean()
                else:
                    l = lock["choices"][f"{arm}-{KS[ki]}-{pname}"]["ridge_global"]
                    if l == 0 and has_bd and not finite_mle(g[0], y, aa, bb):
                        continue
                    w, _ = stable_fit(g, y, LAM[l], None)
                    risk[ki, pi, j] = score(test, w, p[ki])

    payload = dict(ridge=ridge, ranks=ranks) if cal else dict(risk=risk, bayes=bayes, oracle=oracle, ranks=ranks)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **payload)
    tmp.replace(path)


def select():
    choices = {}
    for arm in ["PCA", "Raw"]:
        arrays = []
        for bi in range(4):
            for si in range(3):
                with np.load(DATA / f"cal_{bi}_{si}_2C6_{arm}.npz") as f:
                    arrays.append(f["ridge"])
        vals = np.mean(arrays, axis=0)  # (len(KS), len(PROT), len(GRID), len(LAM))
        for ki, pi in np.ndindex(len(KS), len(PROT)):
            scores = vals[ki, pi].copy()
            scores[~np.isfinite(scores)] = np.inf
            mean_by_lam = scores.mean(axis=0)
            gi = int(mean_by_lam.argmin())
            assert np.isfinite(scores[:, gi]).all()
            choices[f"{arm}-{KS[ki]}-{PROT[pi]}"] = dict(
                ridge_global=gi,
                ridge_lambda=LAM[gi],
                cal_mean_loss=float(mean_by_lam[gi]),
                ridge_cal_width=GRID[int(scores[:, gi].argmin())],
                mean_by_lam=[None if not np.isfinite(v) else float(v) for v in mean_by_lam],
            )
    lock_path = RES / "selection_lock.json"
    dump(
        lock_path,
        dict(
            utc=utc(),
            prereg=PHASH,
            scale_hash=digest(RES / "scale_lock.json"),
            grid=GRID,
            lambda_grid=LAM,
            choices=choices,
        ),
        exclusive=True,
    )
    dump(
        RES / "selection_receipt.json",
        dict(utc=utc(), file="selection_lock.json", sha256=digest(lock_path)),
        exclusive=True,
    )
    print("Selection lock written and hashed.", flush=True)


def run(phase):
    cal = phase == "cal"
    if cal:
        if not (DATA / "cal_scores.npy").exists():
            prep(True)
    else:
        lock = RES / "selection_lock.json"
        receipt = json.loads((RES / "selection_receipt.json").read_text())
        assert digest(lock) == receipt["sha256"]
        if not (DATA / "all_scores.npy").exists():
            prep(False)

    jobs = [
        (cal, b, s, f, a)
        for b in range(4 if cal else 8)
        for s in range(3)
        for f in (["2C6"] if cal else FAMILIES)
        for a in ["PCA", "Raw"]
    ]
    n_workers = min(6, int(os.environ.get("WS_WORKERS", "6")))
    print(f"{utc()} Starting {phase} with {len(jobs)} jobs and {n_workers} workers.", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(worker, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except Exception:
                print("FAIL", futures[fut], flush=True)
                for other in futures:
                    other.cancel()
                raise
            if i % 8 == 0 or i == len(jobs):
                print(utc(), phase, i, len(jobs), flush=True)
    if cal:
        select()


if __name__ == "__main__":
    run(sys.argv[1])
