"""Fit personal heads and summarize Fisher forecasts with four CPU workers."""
import csv
import gzip
import json
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from scipy.special import softmax

# The full fit requires the reward-model study modules on PYTHONPATH.

from common import D, R, key, obj, put, now
from graphs import components
from heads import GRID, MODES, near, error, context, edges, matrix, geometry, fit, ce, accuracy, curves, peak, fisher, ref_root
from pilot_fit import separation

OUT = R
OUT.mkdir(parents=True, exist_ok=True)
ARMS = ("H", "S")
LAM = np.array([0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
SEEDS = (81011, 81012)
METHODS = ("rank", "stable", "old", "pair", "node", "sep")
N_WORKERS = 4


def parallel(fn, items):
    with get_context("fork").Pool(N_WORKERS) as pool:
        return list(pool.imap(fn, items))


def write_rows(path, rows):
    first = next(iter(rows))
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, list(first))
        wr.writeheader()
        wr.writerows(rows)


def scaled(x, c):
    return near(c * x) if x is not None else None


def scale(xs, peaks):
    return float(
        min(
            (
                np.median([error(scaled(x, c), p) for x, p in zip(xs, peaks)]),
                abs(c - 1),
                c,
            )
            for c in np.arange(10, 81) / 40
        )[2]
    )


def boot_index(n):
    return np.random.default_rng(81031).integers(n, size=(5000, n))


def interval(x, stat=np.mean):
    x = np.asarray(x)
    return [float(stat(x)), *np.quantile(stat(x[boot_index(len(x))], axis=1), [0.025, 0.975]).tolist()]


# ---- Conversations & CV folds ----
def recover_conversations(train):
    need = {e["e"] for evs in train.values() for e in evs}
    mapping = {}
    with open(D / "conversations.jsonl", encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            cid = row["conversation_id"]
            for t in {m["turn"] for m in row["conversation_history"]}:
                event = key(cid, t)
                if event in need:
                    assert event not in mapping
                    mapping[event] = cid
    assert set(mapping) == need
    return mapping


def split_folds(u, events, conv):
    ids = np.array([conv[e["e"]] for e in events])
    groups = sorted(set(ids), key=lambda c: key(49001, u, c))
    k = min(5, len(groups))
    if k < 2:
        return []
    folds = []
    for i in range(k):
        valid = groups[i::k]
        tr = [e for e, c in zip(events, ids) if c not in valid]
        va = [e for e, c in zip(events, ids) if c in valid]
        assert tr and va and {conv[e["e"]] for e in tr}.isdisjoint(conv[e["e"]] for e in va)
        folds.append((tr, va))
    assert sum(len(t) for _, t in folds) == len(events)
    return folds


def recession_index(A, y):
    lo, hi = -1, len(GRID)
    while hi - lo > 1:
        mid = (hi + lo) // 2
        geo = geometry(A[:, : GRID[mid]])
        if separation(geo[0], y) == "finite":
            lo = mid
        else:
            hi = mid
    return hi


def evaluate(train_ev, test_ev, arm, candidates, finite=False):
    rr, y = edges(train_ev, arm, G_TEMP)
    er, ey = edges(test_ev, "H", G_TEMP)
    dims = (len(GRID), len(MODES), len(LAM) + 1, 2)
    result = np.zeros(dims)
    pop_scores = np.zeros(2)
    onset = []
    for seed, z in enumerate(G_Z):
        A = matrix(z, rr)
        E = matrix(z, er)
        off = A[:, :32] @ G_POP[arm][seed]
        ev_off = E[:, :32] @ G_POP[arm][seed]
        pop_scores += np.array([ce(ev_off, ey).mean(), accuracy(ev_off, ey).mean()]) / 2
        cut = recession_index(A, y) if finite and arm == "H" else len(GRID)
        onset.append(None if cut == len(GRID) else int(GRID[cut]))
        for j, d in enumerate(GRID):
            ad = A[:, :d]
            ed = E[:, :d]
            G = geometry(ad)
            for k in range(2):
                which = range(len(LAM)) if candidates is None else candidates[j][k]
                for l in which:
                    if l == -1 and j >= cut:
                        result[j, k, l] = np.nan
                        continue
                    w, _ = fit(ad, y, off if k else 0.0, 0.0 if l == -1 else LAM[l], G)
                    logits = ed @ w + (ev_off if k else 0.0)
                    result[j, k, l, 0] += ce(logits, ey).mean() / 2
                    result[j, k, l, 1] += accuracy(logits, ey).mean() / 2
    return result, pop_scores, len(ey), onset


def best(loss):
    return len(LAM) - 1 - np.argmin(loss[..., ::-1], axis=-1)


def _dev_worker(u):
    data = []
    for arm in ARMS:
        res, _, _, _ = evaluate(G_TRAIN[u], G_TEST[u], arm, None)
        data.append(res[:, :, : len(LAM), 0])
    return np.array(data)


def _indiv_worker(u):
    rec = []
    onset_rec = []
    folds = split_folds(u, G_TRAIN[u], G_CONV)
    for a, arm in enumerate(ARMS):
        global_idx = G_GLOBAL[a]
        if folds:
            cv = np.zeros((len(GRID), 2, len(LAM)))
            n = 0
            for tr, va in folds:
                loss, _, size, _ = evaluate(tr, va, arm, None)
                cv += loss[:, :, : len(LAM), 0] * size
                n += size
            assert n == len(edges(G_TRAIN[u], "H", G_TEMP)[1])
            cv_idx = best(cv / n)
        else:
            cv_idx = np.tile(global_idx, (len(GRID), 1))
        candidates = [
            [set([-1, int(global_idx[k]), int(cv_idx[j, k])] + ([0] if arm == "H" else [])) for k in range(2)]
            for j in range(len(GRID))
        ]
        vals, baseline, size, onsets = evaluate(G_TRAIN[u], G_TEST[u], arm, candidates, finite=True)
        onset_rec.append(dict(u=u, arm=arm, folds=len(folds), n_test=size, onset_81011=onsets[0], onset_81012=onsets[1]))
        for j, d in enumerate(GRID):
            for k, mode in enumerate(MODES):
                methods = {"global": int(global_idx[k]), "cv": int(cv_idx[j, k]), "zero": -1}
                if arm == "H":
                    methods["weak"] = 0
                for method, l in methods.items():
                    nll, acc = vals[j, k, l]
                    rec.append(
                        dict(
                            u=u,
                            arm=arm,
                            mode=mode,
                            d=d,
                            method=method,
                            lam=0 if l == -1 else LAM[l],
                            n_test=size,
                            folds=len(folds),
                            nll=nll,
                            acc=acc,
                        )
                    )
                for name, (nll, acc) in [("constant", [np.log(2.0), 0.5]), ("population", baseline)]:
                    rec.append(
                        dict(
                            u=u,
                            arm=arm,
                            mode=mode,
                            d=d,
                            method=name,
                            lam="",
                            n_test=size,
                            folds=len(folds),
                            nll=nll,
                            acc=acc,
                        )
                    )
    return rec, onset_rec


# ---- Fisher audit ----
def incidence_map(events, arm, temp, lp):
    blocks = []
    for ev in events:
        ns = ev["ns"]
        pairs, _ = edges([ev], arm, temp)
        anchor = ev["w"] if arm == "H" else ns[0]
        ix = {tuple(sorted(e)): j for j, e in enumerate(pairs)}
        dif = np.zeros((len(ns), len(pairs)))
        for i, node in enumerate(ns):
            if node == anchor:
                continue
            j = ix[tuple(sorted((node, anchor)))]
            dif[i, j] = 1 if pairs[j][0] == node else -1
        p = softmax(lp[ns])
        blocks.append(np.array([p @ (v - dif) for v in dif]) * np.sqrt(p[:, None] / len(events)))
    return block_diag(*blocks)


def interior(j):
    return int(GRID[j]) if 0 < j < len(GRID) - 1 else None


def _audit_worker(u):
    summ = []
    detail = []
    forecasts = []
    for arm in ARMS:
        events = G_TRAIN[u]
        rows, y = edges(events, arm, G_TEMP)
        B, labs, q = components(rows)
        m = len(rows)
        K = incidence_map(events, arm, G_TEMP, G_LP)
        bf = matrix(G_X, rows)
        rbf = len(geometry(bf)[1])
        assert q == len(geometry(B)[1])
        vals = []
        for seed, z in zip(SEEDS, G_Z):
            A = matrix(z, rows)
            C = ref_root(z, G_LP, events)
            ka = K @ A
            ranks = []
            orig = []
            proj = []
            residual = []
            for d in GRID:
                G = geometry(A[:, :d])
                ranks.append(len(G[1]))
                orig.append(fisher(G, C, d, m))
                proj.append(float(4 * m * np.sum((K @ G[0]) ** 2)))
                residual.append(np.linalg.norm(C[:, :d] - ka[:, :d]) / max(np.linalg.norm(C[:, :d]), 1e-300))
            o = np.array(orig)
            p = np.array(proj)
            ranks = np.array(ranks)
            vals.append([o, p])
            for j, d in enumerate(GRID):
                detail.append(
                    dict(
                        tag=G_TAG,
                        u=u,
                        group=G_GROUPS[u],
                        arm=arm,
                        seed=seed,
                        d=d,
                        q=q,
                        rank_BF=rbf,
                        rank_A=ranks[j],
                        score_old=o[j],
                        score_projector=p[j],
                        C_rel=residual[j],
                    )
                )

            def spread(a):
                t = a[GRID >= q]
                return float(np.ptp(t) / max(t.max(), 1e-300)) if len(t) else None

            maxreldiff = float(np.max(abs(o - p) / np.maximum(np.maximum(o, p), 1e-300)))
            sat = GRID[ranks == rbf]
            summ.append(
                dict(
                    tag=G_TAG,
                    u=u,
                    group=G_GROUPS[u],
                    arm=arm,
                    seed=seed,
                    q=q,
                    m=m,
                    n=len(labs),
                    rank_BF=rbf,
                    saturation=int(sat[0]) if len(sat) else None,
                    rank_nested=bool(all(np.diff(ranks) >= 0)),
                    monotone_tol=bool(np.all(np.diff(p) >= -1e-12 * max(p))),
                    spread_old=spread(o),
                    spread_projector=spread(p),
                    rel_diff=maxreldiff,
                    C_rel=max(residual),
                    old_argmax=int(GRID[np.argmax(o)]),
                    projector_argmax=int(GRID[np.argmax(p)]),
                )
            )
        orig, proj = np.array(vals).mean(axis=0)
        j = np.argmax(orig)
        stable = {eps: interior(np.flatnonzero(proj >= (1 - eps) * max(proj))[0]) for eps in [1e-6, 1e-8, 1e-10]}
        old = interior(j)
        arc = G_ARCH[u, arm]
        assert old == arc["han"] and (q, m, len(labs)) == (arc["q"], arc["m"], arc["n"]), (G_TAG, u, arm, old, arc["han"])
        forecasts.append(
            dict(
                tag=G_TAG,
                u=u,
                group=G_GROUPS[u],
                arm=arm,
                q=q,
                rank=q,
                pair=m,
                node=len(labs),
                old=old,
                argmax=int(GRID[j]),
                stable=stable[1e-8],
                eps6=stable[1e-6],
                eps10=stable[1e-10],
                sep=arc["proposed"] if arm == "H" else None,
            )
        )
    return summ, detail, forecasts


def run_tag(tag):
    global G_TAG, G_TRAIN, G_Z, G_LP, G_TEMP, G_POP, G_TEST, G_CONV, G_GLOBAL, G_GROUPS, G_ARCH, G_X
    G_TAG = tag
    G_TRAIN, participants, G_Z, G_LP, G_TEMP, G_POP = context(tag)
    G_GROUPS = {r["u"]: r["group"] for r in participants}
    G_X = np.load(D / f"features_{tag}.npz")["X"].astype(float)

    # Conversations cache
    conv_path = D / "train_conversations.json"
    if not conv_path.exists():
        G_CONV = recover_conversations(G_TRAIN)
        put(conv_path, G_CONV)
    else:
        G_CONV = obj(conv_path)

    # 1. Fisher audit (geometry, widths, forecast)
    dd = obj(R / f"calibration_{tag}.json")["development"]
    G_ARCH = {(r["u"], r["protocol"]): r for r in dd}
    G_ARCH.update({(r["u"], r["protocol"]): r for r in obj(R / f"predictions_{tag}.json")})
    print(f"[{tag}] Running Fisher audit...", flush=True)
    res_f = parallel(_audit_worker, sorted(G_GROUPS))
    for j, name in enumerate(("geometry", "widths", "forecast")):
        write_rows(OUT / f"{name}_{tag}.csv.gz", [row for l in res_f for row in l[j]])
    print(f"[{tag}] Fisher audit done.", flush=True)

    # 2. Dev ridge selection + parity check
    G_TEST = obj(D / "dev_test.json")
    assert len(G_TEST) == 32
    G_GLOBAL = np.array([[3, 3], [3, 3]])
    u0 = sorted(G_TEST)[0]
    rows0, _ = _indiv_worker(u0)
    for arm in ARMS:
        old_nll, old_acc, _ = curves(G_TRAIN[u0], G_TEST[u0], arm, G_Z, G_TEMP, G_POP)
        for k, mode in enumerate(MODES):
            sel = [r for r in rows0 if r["arm"] == arm and r["mode"] == mode and r["method"] == ("weak" if arm == "H" else "zero")]
            assert np.max(abs(old_nll[k] - [r["nll"] for r in sel])) < 1e-8
            assert np.max(abs(old_acc[k] - [r["acc"] for r in sel])) < 1e-12
    print(f"[{tag}] Dev learning parity sanity passed on {u0}", flush=True)

    dev_scores = np.array(parallel(_dev_worker, sorted(G_TEST))).mean(axis=(0, 2))
    choice = best(dev_scores)
    put(
        OUT / f"dev_lock_{tag}.json",
        dict(
            utc=now(),
            tag=tag,
            arms=ARMS,
            modes=MODES,
            candidates=LAM.tolist(),
            dev_mean=dev_scores.tolist(),
            indices=choice.tolist(),
            lambda_selected=LAM[choice].tolist(),
        ),
    )
    print(f"[{tag}] Dev lock selected lambdas: {LAM[choice].tolist()}", flush=True)

    # 3. Blind evaluation learning curves
    G_TEST = obj(D / "blind_test.json")
    assert len(G_TEST) == 128
    G_GLOBAL = choice
    records = []
    onsets = []
    with get_context("fork").Pool(N_WORKERS) as pool:
        for i, (r, o) in enumerate(pool.imap(_indiv_worker, sorted(G_TEST)), 1):
            records.extend(r)
            onsets.extend(o)
            if i % 32 == 0:
                print(f"[{tag}] learning blind users {i}/128 ({now()})", flush=True)
    write_rows(OUT / f"learning_users_{tag}.csv.gz", records)
    write_rows(OUT / f"recession_cv_{tag}.csv", onsets)

    # 4. Aggregate summaries
    summarize_tag(tag)


def summarize_tag(tag):
    # Peak tables
    ff = pd.read_csv(OUT / f"forecast_{tag}.csv.gz").sort_values("u")
    curves_df = pd.read_csv(R / f"curves_{tag}.csv.gz")
    observed = {(r["u"], r["protocol"], r["mode"]): r["peak"] for r in obj(R / f"outcomes_{tag}.json")}
    for idx, g in curves_df.groupby(["u", "protocol", "mode"]):
        assert peak(g.sort_values("d").nll.values) == observed[idx]
    dd = {(r["u"], r["protocol"]): r["obs"] for r in obj(R / f"calibration_{tag}.json")["development"]}

    scored = []
    scales = []
    for arm in ARMS:
        dev_f = ff[(ff.arm == arm) & (ff.group == "dev")]
        blind_f = ff[(ff.arm == arm) & (ff.group == "blind")]

        def safe(x):
            return int(x) if pd.notna(x) else None

        for i, mode in enumerate(MODES):
            dp = [dd[u, arm][i] for u in dev_f.u]
            for meth in METHODS:
                if meth == "sep" and arm != "H":
                    continue
                c = scale([safe(x) for x in dev_f[meth]], dp)
                scales.append(dict(tag=tag, arm=arm, mode=mode, method=meth, c=c))
                for u, x in zip(blind_f.u, blind_f[meth]):
                    obs = observed[u, arm, mode]
                    for cal, v in [("raw", 1.0), ("cal", c)]:
                        pred = scaled(safe(x), v)
                        scored.append(
                            dict(
                                tag=tag,
                                u=u,
                                arm=arm,
                                mode=mode,
                                method=meth,
                                setting=cal,
                                forecast=pred,
                                peak=obs,
                                error=error(pred, obs),
                                hit=obs is not None and obs == pred,
                            )
                        )
    pd.DataFrame(scales).to_csv(OUT / f"scales_{tag}.csv", index=False)
    pd.DataFrame(scored).to_csv(OUT / f"peak_errors_{tag}.csv.gz", index=False)
    df = pd.DataFrame(scored)
    stats = df.groupby(["tag", "arm", "mode", "setting", "method"], as_index=False).agg(
        n=("u", "size"),
        peaks=("peak", "count"),
        median=("error", "median"),
        mean=("error", "mean"),
        hit=("hit", "mean"),
        hits=("hit", "sum"),
    )
    stats.to_csv(OUT / f"peak_summary_{tag}.csv", index=False)

    # Learning tables
    raw = pd.read_csv(OUT / f"learning_users_{tag}.csv.gz")
    q_map = ff[ff.group == "blind"].set_index(["u", "arm"]).q.to_dict()
    archive = curves_df.rename(columns={"protocol": "arm", "accuracy": "acc"})
    weak = raw[((raw.arm == "S") & (raw.method == "zero")) | ((raw.arm == "H") & (raw.method == "weak"))]
    eq = archive.merge(weak, on=["u", "arm", "mode", "d"], validate="one_to_one")
    assert len(eq) == len(weak) == 128 * 2 * 2 * len(GRID)
    max_nll = float(np.max(abs(eq.nll_x - eq.nll_y)))
    max_acc = float(np.max(abs(eq.acc_x - eq.acc_y)))
    assert max_nll < 1e-7 and max_acc < 1e-12, (max_nll, max_acc)
    put(OUT / f"learning_parity_{tag}.json", dict(tag=tag, rows=len(eq), max_nll_abs=max_nll, max_acc_abs=max_acc))

    atq = raw[raw.d == np.array([near(q_map[u, a]) for u, a in zip(raw.u, raw.arm)])].copy()
    atq["d"] = 0
    raw = pd.concat([raw, atq])
    table = raw.groupby(["arm", "mode", "d", "method"], as_index=False).agg(
        n=("nll", "count"),
        nll_med=("nll", "median"),
        nll_mean=("nll", "mean"),
        acc_med=("acc", "median"),
        acc_mean=("acc", "mean"),
    )
    table.to_csv(OUT / f"learning_summary_{tag}.csv", index=False)

    paired = []
    for (arm, mode, d), g in raw.groupby(["arm", "mode", "d"]):
        for metric in ["nll", "acc"]:
            wide = g.pivot(index="u", columns="method", values=metric).sort_index()
            for tuned in ["global", "cv"]:
                for ref in ["constant", "population", "zero"] + (["weak"] if arm == "H" else []):
                    # Positive means tuned is BETTER than ref (lower nll or higher acc)
                    vals = (wide[ref] - wide[tuned]).dropna() * (1 if metric == "nll" else -1)
                    point, lo, hi = interval(vals) if len(vals) else [np.nan] * 3
                    paired.append(
                        dict(
                            arm=arm,
                            mode=mode,
                            d=d,
                            method=tuned,
                            ref=ref,
                            metric=metric,
                            n=len(vals),
                            mean=point,
                            lo=lo,
                            hi=hi,
                        )
                    )
    pd.DataFrame(paired).to_csv(OUT / f"learning_paired_{tag}.csv", index=False)
    print(f"[{tag}] Summary complete (max_nll_parity={max_nll:.2e}, max_acc_parity={max_acc:.2e})", flush=True)


if __name__ == "__main__":
    tags = sys.argv[1:] or ["rmq", "rml"]
    for t in tags:
        run_tag(t)
