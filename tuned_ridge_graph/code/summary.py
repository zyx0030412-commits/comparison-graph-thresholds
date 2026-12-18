"""Paired bootstrap summary, fixed-width contrasts, oracle checks, and formal decision ."""
import csv
from common import *


def write_csv(name, rows):
    with (RES / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def stats(a):
    lo, hi = np.quantile(a, [0.025, 0.975])
    return float(lo), float(hi)


blocks, prompts = samples(96, True)
NBOOT = len(blocks)
weights = np.stack([np.bincount(i, minlength=96) / 96.0 for i in prompts[:, 0]])
weights = np.ascontiguousarray(weights.T)


def boot(risk):
    """risk: 8 blocks x 3 seeds x widths x 96 prompts."""
    vals = (risk @ weights).transpose(3, 0, 1, 2)
    out = np.empty((NBOOT, risk.shape[2]))
    for start in range(0, NBOOT, 128):
        h = np.arange(start, min(start + 128, NBOOT))
        draws = vals[h[:, None], blocks[h]]
        out[h] = np.median(draws.reshape(len(h), 24, -1), axis=1)
    point = np.median(risk.mean(-1), axis=(0, 1))
    return point, out


def read_risk(b, s, f, arm):
    with np.load(DATA / f"blind_{b}_{s}_{f}_{arm}.npz") as z:
        assert np.array_equal(z["ranks"], np.minimum(GRID, Q[f]))
        return z["risk"]


def load_arm(arm):
    return {
        f: np.stack([np.stack([read_risk(b, s, f, arm) for s in range(3)]) for b in range(8)])
        for f in FAMILIES
    }


def main():
    curves, comp, minima, fixed, oracle = [], [], [], [], []
    choices = json.loads((RES / "selection_lock.json").read_text())["choices"]

    for arm in ["PCA", "Raw"]:
        data = load_arm(arm)
        for ki, pi in np.ndindex(len(KS), len(PROT)):
            k = KS[ki]
            pname = PROT[pi]
            sel = choices[f"{arm}-{k}-{pname}"]
            lam = sel["ridge_lambda"]
            base = dict(arm=arm, k=k, protocol=pname, lam=lam)
            pts, boots = {}, {}
            for f in FAMILIES:
                r = data[f][:, :, ki, pi]
                pt, bt = boot(r)
                pts[f], boots[f] = pt, bt
                qs = np.quantile(bt, [0.025, 0.975], axis=0)
                for j, d in enumerate(GRID):
                    curves.append(dict(
                        **base,
                        family=f,
                        q=Q[f],
                        d=d,
                        median=float(pt[j]),
                        lo=float(qs[0, j]),
                        hi=float(qs[1, j]),
                        n_finite=int(np.isfinite(r[:, :, j]).all(-1).sum()),
                    ))
            for f1, f2 in [("C12", "4C3"), ("2C6", "C3C9")]:
                ok = np.isfinite(pts[f1]) & np.isfinite(pts[f2])
                for f in (f1, f2):
                    r = data[f][:, :, ki, pi]
                    ok &= np.isfinite(r).all(axis=(0, 1, 3))
                if not ok.any():
                    raise RuntimeError(f"No complete comparison widths for {base} {f1} vs {f2}")
                ds = np.asarray(GRID)[ok]
                cells = {}
                best_d = {}
                best_loss = {}
                for f in (f1, f2):
                    point = pts[f][ok]
                    best_idx = int(point.argmin())  # smallest width on ties
                    best_d[f] = int(ds[best_idx])
                    best_loss[f] = float(point[best_idx])
                    cells[f] = boots[f][:, ok].min(axis=1)
                    lo, hi = stats(cells[f])
                    minima.append(dict(
                        **base,
                        family=f,
                        q=Q[f],
                        paired_with=f2 if f == f1 else f1,
                        d=best_d[f],
                        loss=best_loss[f],
                        lo=lo,
                        hi=hi,
                        complete_widths=int(len(ds)),
                    ))
                delta = best_loss[f1] - best_loss[f2]
                lo, hi = stats(cells[f1] - cells[f2])
                comp.append(dict(
                    **base,
                    first=f1,
                    second=f2,
                    d_first=best_d[f1],
                    d_second=best_d[f2],
                    loss_first=best_loss[f1],
                    loss_second=best_loss[f2],
                    delta=float(delta),
                    lo=lo,
                    hi=hi,
                    complete_widths=int(len(ds)),
                ))
                for d in [192, 224, 264]:
                    j = GRID.index(d)
                    if ok[j]:
                        flo, fhi = stats(boots[f1][:, j] - boots[f2][:, j])
                        fdelta = float(pts[f1][j] - pts[f2][j])
                        l1, l2 = float(pts[f1][j]), float(pts[f2][j])
                    else:
                        flo = fhi = fdelta = l1 = l2 = np.nan
                    fixed.append(dict(
                        **base,
                        first=f1,
                        second=f2,
                        d=d,
                        loss1=l1,
                        loss2=l2,
                        delta=fdelta,
                        lo=flo,
                        hi=fhi,
                    ))
        del data

    for f in FAMILIES:
        oscores, bscores = [], []
        for b in range(8):
            oo, bb = [], []
            for s in range(3):
                with np.load(DATA / f"blind_{b}_{s}_{f}_PCA.npz") as z:
                    oo.append(z["oracle"])
                    bb.append(z["bayes"])
            oscores.append(oo)
            bscores.append(bb)
        oo, bb = np.array(oscores), np.array(bscores)
        pt, bt = boot(oo)
        for ki, k in enumerate(KS):
            lo, hi = stats(bt[:, ki])
            oracle.append(dict(
                family=f,
                q=Q[f],
                k=k,
                oracle=float(pt[ki]),
                lo=lo,
                hi=hi,
                bayes=float(bb[0, 0, ki].mean()),
                max_prompt_gap=float(abs(oo[:, :, ki] - bb[:, :, ki]).max()),
            ))

    for name, rows in [
        ("curves", curves),
        ("comparisons", comp),
        ("best", minima),
        ("fixed_width", fixed),
        ("oracle", oracle),
    ]:
        write_csv(name + ".csv", rows)

    def get_row(arm, k, proto, first="C12", second="4C3"):
        return next(
            r for r in comp
            if r["arm"] == arm and r["k"] == k and r["protocol"] == proto
            and r["first"] == first and r["second"] == second
        )

    r_inf = get_row("PCA", 224, "Vinf", "C12", "4C3")
    p1 = bool(r_inf["delta"] < 0.0 and r_inf["hi"] < 0.0)

    finite_vs = ["V1", "V8", "V32", "V128", "V512"]
    finite_rows_224 = [get_row("PCA", 224, v, "C12", "4C3") for v in finite_vs]
    sig_finite = [r["protocol"] for r in finite_rows_224 if r["hi"] < 0.0]
    p2 = len(sig_finite) > 0
    v_star = sig_finite[0] if p2 else None

    rows_128 = [get_row("PCA", 128, v, "C12", "4C3") for v in NOISE_PROTS]
    p3 = all(r["lo"] <= 0.0 <= r["hi"] for r in rows_128)

    rows_eq_224 = [get_row("PCA", 224, v, "2C6", "C3C9") for v in NOISE_PROTS]
    p4 = all(r["lo"] <= 0.0 <= r["hi"] for r in rows_eq_224)

    if not p1:
        verdict = "INCONCLUSIVE"
    elif p1 and p2 and p3:
        verdict = "CRITERIA MET"
    else:
        verdict = "CRITERIA NOT MET"

    decision = dict(
        utc=utc(),
        prereg=PHASH,
        selection_sha256=digest(RES / "selection_lock.json"),
        verdict=verdict,
        P1=dict(passed=p1, row=r_inf),
        P2=dict(passed=p2, V_star=v_star, significant_finite_Vs=sig_finite, rows=finite_rows_224),
        P3=dict(passed=p3, rows=rows_128),
        P4=dict(passed=p4, rows=rows_eq_224),
        smooth_reference_224=get_row("PCA", 224, "smooth", "C12", "4C3"),
        raw_224=[get_row("Raw", 224, v, "C12", "4C3") for v in PROT],
        pca_448=[get_row("PCA", 448, v, "C12", "4C3") for v in PROT],
    )
    dump(RES / "decision.json", decision)
    print(f"Summary complete. Verdict: {verdict} (P1={p1}, P2={p2}, V*={v_star}, P3={p3}, P4={p4})", flush=True)


if __name__ == "__main__":
    main()
