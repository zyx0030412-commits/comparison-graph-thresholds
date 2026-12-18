"""Independent verification of bootstrap, reproduction checks of the earlier tuned-ridge study, and oracle numbers."""
import csv
import scipy
from common import *
from design_checks import topology


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load_pca_risk(family):
    return np.array([
        [np.load(DATA / f"blind_{b}_{s}_{family}_PCA.npz")["risk"] for s in range(3)]
        for b in range(8)
    ])


def verify():
    comps = table(RES / "comparisons.csv")
    best = table(RES / "best.csv")
    fixed = table(RES / "fixed_width.csv")
    curves = table(RES / "curves.csv")
    oracles = table(RES / "oracle.csv")

    assert len(comps) == 2 * len(KS) * len(PROT) * 2  # 2 coordinate bases * 3 k * 7 prot * 2 pairs = 84
    assert len(best) == 2 * len(comps)
    assert len(fixed) == 3 * len(comps)
    assert len(curves) == 2 * len(KS) * len(PROT) * len(FAMILIES) * len(GRID)

    # Independent bootstrap replay directly from cached .npz files
    rng = np.random.default_rng(224240)
    block = rng.integers(8, size=(2000, 8))
    prompts = rng.integers(96, size=(2000, 96))

    cache = {f: load_pca_risk(f) for f in FAMILIES}
    max_err = 0.0
    for f1, f2 in [("C12", "4C3"), ("2C6", "C3C9")]:
        aa, bb = cache[f1], cache[f2]  # (8, 3, 3, 7, 28, 96)
        for ki, k in enumerate(KS):
            for pi, pname in enumerate(PROT):
                a_sub = aa[:, :, ki, pi]  # (8, 3, 28, 96)
                b_sub = bb[:, :, ki, pi]
                ok = np.isfinite(a_sub).all(axis=(0, 1, 3)) & np.isfinite(b_sub).all(axis=(0, 1, 3))
                a_ok = a_sub[:, :, ok]
                b_ok = b_sub[:, :, ok]
                def mincurve(r):
                    return np.median(np.mean(r, axis=-1), axis=(0, 1)).min(axis=-1)
                val = mincurve(a_ok) - mincurve(b_ok)
                paired = np.array([
                    mincurve(np.take(a_ok[b], p, axis=-1)) - mincurve(np.take(b_ok[b], p, axis=-1))
                    for b, p in zip(block, prompts)
                ])
                lo, hi = np.quantile(paired, [0.025, 0.975])
                row = next(
                    r for r in comps
                    if r["arm"] == "PCA" and int(r["k"]) == k and r["protocol"] == pname
                    and r["first"] == f1 and r["second"] == f2
                )
                err = max(abs(val - float(row["delta"])), abs(lo - float(row["lo"])), abs(hi - float(row["hi"])))
                max_err = max(max_err, float(err))
    assert max_err < 1e-9, f"Bootstrap discrepancy {max_err}"

    # reproduction checks of the earlier tuned-ridge study
    prev_res = Path(os.environ["ROOT"]) / "earlier_tuned_ridge/results"
    prev_comps = table(prev_res / "comparisons.csv")
    prev_oracle = table(prev_res / "oracle.csv")

    def find_comp(rows, proto, arm="PCA", k=224, f1="C12", f2="4C3", method=None):
        return next(
            r for r in rows
            if r["arm"] == arm and int(r["k"]) == k and r["protocol"] == proto
            and r["first"] == f1 and r["second"] == f2
            and (method is None or r["method"] == method)
        )

    cur_v8 = find_comp(comps, "V8")
    prev_raw8 = find_comp(prev_comps, "raw8", method="Ridge-global")
    cur_smooth = find_comp(comps, "smooth")
    prev_smooth = find_comp(prev_comps, "smooth", method="Ridge-global")

    raw8_diff = abs(float(cur_v8["delta"]) - float(prev_raw8["delta"]))
    smooth_diff = abs(float(cur_smooth["delta"]) - float(prev_smooth["delta"]))

    cur_o4c3 = float(next(r for r in oracles if r["family"] == "4C3" and int(r["k"]) == 224)["oracle"])
    cur_oc12 = float(next(r for r in oracles if r["family"] == "C12" and int(r["k"]) == 224)["oracle"])
    cur_b224 = float(next(r for r in oracles if r["family"] == "C12" and int(r["k"]) == 224)["bayes"])
    prev_o4c3 = float(next(r for r in prev_oracle if r["family"] == "4C3" and int(r["k"]) == 224)["oracle"])
    prev_oc12 = float(next(r for r in prev_oracle if r["family"] == "C12" and int(r["k"]) == 224)["oracle"])

    assert raw8_diff < 1e-9, f"V8 vs earlier raw8 mismatch: {raw8_diff}"
    assert smooth_diff < 1e-9, f"smooth vs earlier smooth mismatch: {smooth_diff}"
    assert abs(cur_o4c3 - 0.5861) < 1e-3, f"4C3 oracle {cur_o4c3} far from 0.5861"
    assert abs(cur_oc12 - 0.5645) < 1e-3, f"C12 oracle {cur_oc12} far from 0.5645"
    assert abs(cur_o4c3 - prev_o4c3) < 1e-9
    assert abs(cur_oc12 - prev_oc12) < 1e-9

    counts = {
        phase: len(list(DATA.glob(glob)))
        for phase, glob in [("cal", "cal_*_2C6_*.npz"), ("blind", "blind_[0-7]_*.npz")]
    }
    assert counts == {"cal": 24, "blind": 192}, counts

    ans = dict(
        utc=utc(),
        prereg_sha256=digest(WS / "prereg.md"),
        selection_sha256=digest(RES / "selection_lock.json"),
        complete_tasks=counts,
        topology=topology(),
        max_bootstrap_discrepancy=max_err,
        reproduction_checks=dict(
            v8_vs_prev_raw8=dict(
                cur_delta=float(cur_v8["delta"]),
                cur_ci=[float(cur_v8["lo"]), float(cur_v8["hi"])],
                prev_delta=float(prev_raw8["delta"]),
                prev_ci=[float(prev_raw8["lo"]), float(prev_raw8["hi"])],
                abs_diff=raw8_diff,
            ),
            smooth_vs_prev_smooth=dict(
                cur_delta=float(cur_smooth["delta"]),
                cur_ci=[float(cur_smooth["lo"]), float(cur_smooth["hi"])],
                prev_delta=float(prev_smooth["delta"]),
                prev_ci=[float(prev_smooth["lo"]), float(prev_smooth["hi"])],
                abs_diff=smooth_diff,
            ),
            oracle_k224=dict(
                cur_4C3=cur_o4c3,
                prev_4C3=prev_o4c3,
                abs_diff_4C3=abs(cur_o4c3 - prev_o4c3),
                cur_C12=cur_oc12,
                prev_C12=prev_oc12,
                abs_diff_C12=abs(cur_oc12 - prev_oc12),
                bayes_k224=cur_b224,
            ),
        ),
        numpy=np.__version__,
        scipy=scipy.__version__,
        python=sys.version,
        worker_limit=min(6, int(os.environ.get("WS_WORKERS", "6"))),
        cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    )
    dump(RES / "verification.json", ans)
    print("All verification and reproduction checks of the earlier tuned-ridge study passed!", flush=True)
    print(json.dumps(ans["reproduction_checks"], indent=2), flush=True)


if __name__ == "__main__":
    verify()
