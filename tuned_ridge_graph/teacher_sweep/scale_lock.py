"""earlier study: regenerate scale_lock.json for the new teacher dimensions using earlier study's rule.
Ascending scales {1,1.5,2,3,4,6,8,12}; complete-graph oracle at PCA d=k, 4 calibration folds, earlier study ridge grid;
first scale with tuned oracle loss <= 0.55 wins, else lowest oracle loss (smaller scale on ties). Port of
earlier study calibrate_scale.evaluate_teacher / ridge_risks (parity and GD checks omitted)."""
from common import *
from design import ALL


def complete_edges(n):
    return tuple(np.broadcast_to(col, (n, len(col))) for col in ALL.T)


def ridge_risks(g, y, X, p):
    risks, start = [], None
    for lam in reversed(LAM):
        w, start = stable_fit(g, y, lam, start)
        risks.append(score(X, w, p).mean())
    return np.array(risks[::-1])


def evaluate_teacher(pc, unit, k):
    folds = []
    for fold in range(4):
        idx = np.arange(24 * fold, 24 * (fold + 1))
        ext = np.setdiff1d(np.arange(96), idx)
        tr = []
        for a, b in [complete_edges(24), *(ordered_edges(idx, s, "2C6") for s in range(3))]:
            A = diff(pc[:, :, :k], idx, a, b).reshape(-1, k)
            tr.append((a, b, A, geometry(A)))
        folds.append((idx, ext, eval_features(pc[:, :, :k], ext), tr))
    rows = []
    for scale in [1, 1.5, 2, 3, 4, 6, 8, 12]:
        teacher = unit * scale
        oracle, smooth, ent = [], [], []
        for idx, ext, X, tr in folds:
            z = eval_features(teacher, ext)
            p = expit(z)
            ent.append((np.logaddexp(0, z) - p * z).mean())
            for group, (a, b, A, g) in enumerate(tr):
                if group == 0:
                    y = expit(diff(teacher, idx, a, b)).ravel()
                    oracle.append(ridge_risks(g, y, X, p))
                else:
                    smooth.append(ridge_risks(g, labels(group - 1, idx, teacher, a, b)["smooth"], X, p))
        o, sm = np.mean(oracle, 0), np.mean(smooth, 0)
        oi, si = int(o.argmin()), int(sm.argmin())
        rows.append(dict(k=k, scale=scale, oracle=float(o[oi]), smooth=float(sm[si]), bayes=float(np.mean(ent)),
                         oracle_lambda=LAM[oi], smooth_lambda=LAM[si], gate=bool(o[oi] <= .55)))
        print(rows[-1], flush=True)
        if rows[-1]["gate"]:
            break
    return rows, next((r for r in rows if r["gate"]), min(rows, key=lambda r: (r["oracle"], r["scale"])))


def one(args):
    k, ki = args
    pc = np.load(DATA / "cal_PCA.npy", mmap_mode="r")
    unit = np.load(DATA / "cal_scores.npy", mmap_mode="r")[ki]
    assert abs(np.std(unit[:, CAL_ALL[:, 0]] - unit[:, CAL_ALL[:, 1]]) - 1) < 1e-12
    return evaluate_teacher(pc, np.asarray(unit), k)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    prep(True)
    with ProcessPoolExecutor(max_workers=min(8, len(KS))) as pool:
        res = list(pool.map(one, [(k, i) for i, k in enumerate(KS)]))
    dump(RES / "scale_lock.json", dict(utc=utc(), chosen=[r[1] for r in res], search=[x for r in res for x in r[0]], prereg=PHASH), True)
    print("scale lock written", flush=True)
