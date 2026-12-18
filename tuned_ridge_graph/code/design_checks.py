"""Pre-blind design, label-stream, and separation sanity checks (prompts 0-95 only)."""
from common import *
from fit import separation
from experiment import finite_mle


def topology():
    checks = {}
    for family in FAMILIES:
        a, b = edges(family)
        inc = np.eye(12)[a] - np.eye(12)[b]
        degrees = (inc ** 2).sum(0).astype(int)
        assert len(set(tuple(sorted(e)) for e in zip(a, b))) == len(a)
        assert np.array_equal(degrees, [2] * 12)
        assert np.linalg.matrix_rank(inc) * 24 == Q[family]
        checks[family] = dict(m=24 * len(a), q=Q[family], degrees=degrees.tolist())
    return checks


def label_checks():
    teacher = np.load(DATA / "cal_scores.npy", mmap_mode="r")
    chosen = json.loads((RES / "scale_lock.json").read_text())["chosen"]
    checked = 0
    for b in range(4):
        idx = 24 * b + np.arange(24)
        for seed in range(3):
            aa, bb = ordered_edges(idx, seed, "2C6")
            for unit, row in zip(teacher, chosen):
                t = unit * row["scale"]
                ours = labels(seed, idx, t, aa, bb)
                parent = pilot_labels(seed, idx, t, aa, bb)
                assert np.array_equal(ours["V1"], parent["hard"])
                assert np.array_equal(ours["V8"], parent["raw8"])
                assert np.array_equal(ours["Vinf"], parent["oracle"])
                assert np.array_equal(ours["smooth"], parent["smooth"])
                # Verify strict nestedness via integer vote counts
                c1 = np.rint(ours["V1"]).astype(int)
                c8 = np.rint(ours["V8"] * 8).astype(int)
                c32 = np.rint(ours["V32"] * 32).astype(int)
                c128 = np.rint(ours["V128"] * 128).astype(int)
                c512 = np.rint(ours["V512"] * 512).astype(int)
                assert np.all((0 <= c1) & (c1 <= c8) & (c8 <= c32) & (c32 <= c128) & (c128 <= c512) & (c512 <= 512))
                assert np.all((c8 - c1 <= 7) & (c32 - c8 <= 24) & (c128 - c32 <= 96) & (c512 - c128 <= 384))
                checked += 288
    return checked


def sep_check():
    pc = np.load(DATA / "cal_PCA.npy", mmap_mode="r")
    idx = np.arange(24)
    aa, bb = ordered_edges(idx, 0, "2C6")
    A = diff(pc, idx, aa, bb).reshape(288, -1)
    t = np.load(DATA / "cal_scores.npy")[1] * json.loads((RES / "scale_lock.json").read_text())["chosen"][1]["scale"]
    ys = labels(0, idx, t, aa, bb)
    checks = []
    for d in [8, 64, 192, 264]:
        u = geometry(A[:, :d])[0]
        for pn in PROT:
            y = ys[pn]
            has_bd = bool(np.any((y == 0) | (y == 1)))
            finite = True if not has_bd else finite_mle(u, y, aa, bb)
            ref = separation(u, y) == "finite"
            assert finite == ref, (d, pn, finite, ref)
            checks.append(dict(d=d, protocol=pn, has_boundary=has_bd, finite=finite))
    return checks


def preblind():
    if not (DATA / "cal_scores.npy").exists():
        prep(True)
    splits = [set(range(96)), set(range(96, 288)), set(range(288, 384))]
    assert sum(map(len, splits)) == len(set.union(*splits)) == 384
    assert len(GRID) == 28 and len(LAM) == 9
    x = get_shards(True)
    with np.load(DATA / "transform.npz") as t:
        z = (x - t["center"]) / t["rms"]
        pc = np.load(DATA / "cal_PCA.npy", mmap_mode="r")
        raw = np.load(DATA / "cal_Raw.npy", mmap_mode="r")
        coeff = t["basis"]
        assert np.all(coeff[np.abs(coeff).argmax(0), np.arange(896)] > 0)
        assert np.array_equal(t["raw_order"], np.argsort(-z.reshape(-1, 896).var(0), kind="stable"))
        deviation = max(np.max(abs(z[:4] @ coeff[:, :d] - pc[:4, :, :d])) for d in GRID)
        assert deviation < 1e-10 and np.array_equal(z[:, :, t["raw_order"][:max(GRID)]], raw)
    out = dict(
        utc=utc(),
        prereg_sha256=PHASH,
        grid_len=len(GRID),
        grid=GRID,
        lambda_grid=LAM,
        split_sizes=list(map(len, splits)),
        topology=topology(),
        calibration_edge_checks=label_checks(),
        PCA_prefix_max_error=float(deviation),
        separation_checks=sep_check(),
    )
    dump(RES / "design_sanity.json", out, exclusive=False)
    print("Pre-blind design sanity checks passed.", flush=True)


if __name__ == "__main__":
    preblind()
