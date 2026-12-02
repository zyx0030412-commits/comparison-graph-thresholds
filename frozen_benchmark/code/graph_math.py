"""Small CPU checks for the comparison-graph report. Run without arguments."""
from itertools import combinations, product
from math import prod
import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import expit
from scipy.stats import chi2


def incidence(n, edges):
    matrix = np.zeros((len(edges), n))
    for row, (i, j) in enumerate(edges):
        matrix[row, i], matrix[row, j] = 1, -1
    return matrix


def cycles(sizes):
    edges, offset = [], 0
    for size in sizes:
        edges.extend((offset + i, offset + (i + 1) % size) for i in range(size))
        offset += size
    return incidence(offset, edges)


def ring_check():
    rng = np.random.default_rng(8812)
    B = cycles([8])
    tr = np.trace(np.linalg.pinv(B @ B.T))
    K8 = incidence(8, list(combinations(range(8), 2)))
    print(f"K8 m={len(K8)} q={np.linalg.matrix_rank(K8)}; C8 q={np.linalg.matrix_rank(B)} trace={tr:.5f}")
    for d in [12, 20]:
        X = rng.normal(size=(6000, 8, d))
        A = B @ X
        eps = rng.normal(size=(6000, 8, 1))
        w = np.linalg.pinv(A) @ eps
        noise = np.sum(w[:, :, 0] ** 2, axis=1)
        resid = np.sum((A @ w - eps)[:, :, 0] ** 2, axis=1)
        print(f"C8 d={d} MC={noise.mean():.5f} SE={noise.std(ddof=1)/np.sqrt(len(noise)):.5f}"
              f" theory={tr/(d-8):.5f} residual_energy={resid.mean():.5f}")
        if d == 20:
            pinv = np.linalg.pinv(A)
            node_w = pinv @ (B @ rng.normal(size=(6000, 8, 1)))
            cycle_w = pinv @ np.ones((8, 1))
            duplicates = np.concatenate([A, A], axis=1)
            copies = np.linalg.pinv(duplicates) @ np.concatenate([eps, eps], axis=1)
            new_eps = rng.normal(size=eps.shape)
            revotes = np.linalg.pinv(duplicates) @ np.concatenate([eps, new_eps], axis=1)
            print(f"C8 d=20 node noise={np.mean(np.sum(node_w**2, axis=1)):.5f}"
                  f" theory={7/12:.5f}; cycle max |w|={np.abs(cycle_w).max():.2e};"
                  f" copies max diff={np.abs(copies-w).max():.2e};"
                  f" fresh revotes={np.mean(np.sum(revotes**2, axis=1)):.5f} theory={tr/24:.5f}")


def controls():
    rng = np.random.default_rng(4208)
    B = cycles([3])
    s = rng.normal(size=(300, 3))
    z = s @ B.T
    # Reversing all three edges exchanges (1,1,1) with (0,0,0).
    loss_gap = np.logaddexp(0, -z).sum(1) - np.logaddexp(0, z).sum(1)
    weights = np.array([1., 2., 3.])
    delta = .15 / weights
    cut = B @ np.array([1., 0., -1.])
    cut *= np.linalg.norm(delta) / np.linalg.norm(cut)
    print(f"triangle hard max loss gap={np.max(np.abs(loss_gap)):.2e};"
          f" soft weighted cycle grad={np.linalg.norm(B.T@(weights*delta)):.2e};"
          f" matched-L2 cut grad={np.linalg.norm(B.T@(weights*cut)):.5f};"
          f" one hard edge grad gap={np.linalg.norm(B[0]):.5f}")
    for sizes in ([12], [3]*4, [6, 6], [3, 9]):
        B = cycles(sizes)
        q = np.linalg.matrix_rank(B)
        tr = np.linalg.eigvalsh(B.T @ B)
        # At d>=q a sign pattern is realizable iff no component is a directed cycle.
        possible = 0
        for signs in product((0, 1), repeat=12):
            offset, ok = 0, True
            for size in sizes:
                ok &= len(set(signs[offset:offset+size])) > 1
                offset += size
            possible += ok
        assert possible == prod(2**k - 2 for k in sizes)
        print(f"{str(sizes):14} m=12 q={q:2d} trace={sum(1/tr[tr>1e-8]):.5f}"
              f" hard separable={possible}/4096")


def fit_edge_logits(A, y):
    """Optimize in an orthonormal basis of attainable logits, then lift by SVD."""
    u, sv, vt = np.linalg.svd(A, full_matrices=False)
    keep = sv > sv[0] * 1e-12
    u, sv, vt = u[:, keep], sv[keep], vt[keep]
    c = np.zeros(len(sv))
    for _ in range(35):
        p = expit(u @ c)
        grad = u.T @ (p-y)
        if np.linalg.norm(grad) < 2e-11:
            return vt.T @ (c / sv)
        c -= np.linalg.solve(u.T @ ((p*(1-p))[:, None] * u), grad)
    raise ArithmeticError("BT solver failed to converge")


def soft_bt():
    rng = np.random.default_rng(7391)
    nodes, weights = hermgauss(80)
    dims = (4, 6, 7, 8, 9, 10, 11, 12, 14, 18)
    graphs = [cycles([3]*4), cycles([12])]
    # A fixed, feature-independent soft-label realization (conditional theorem).
    # Identical ordered vector in each design; fresh-test clean probabilities are 1/2.
    y = rng.uniform(.20, .80, 12)
    samples = 1000
    risks = np.empty((len(graphs), len(dims), samples))
    norms = np.empty_like(risks)
    for rep in range(samples):
        X = rng.normal(size=(12, max(dims)))
        for i, B in enumerate(graphs):
            for j, d in enumerate(dims):
                w = fit_edge_logits(B @ X[:, :d], y)
                length = np.linalg.norm(w)
                # For independent Gaussian test vertices the logit is N(0, 2||w||^2).
                z = 2 * length * nodes
                risks[i,j,rep] = weights @ (np.logaddexp(0, z)-z/2) / np.sqrt(np.pi)
                norms[i,j,rep] = length**2
    print("soft BT dims:", *dims)
    for i, B in enumerate(graphs):
        q = np.linalg.matrix_rank(B)
        medians = np.median(risks[i], axis=1)
        print(f"q={q:2d} median fresh-pair clean NLL:", " ".join(f"{x:.4f}" for x in medians))
        # For d>=q the saturated minimum-norm node scores have fixed norm.
        energy = np.linalg.norm(fit_edge_logits(B, y))**2
        j = dims.index(18)
        ratios = energy / norms[i,j]
        print(f"q={q:2d} d=18 median energy/||w||^2 = {np.median(ratios):.3f}"
              f" chi2 median={chi2.median(18-q+1):.3f};"
              f" mean ||w||^2={norms[i,j].mean():.4f} theory={energy/(18-q-1):.4f}")


def ridge_bt(A, y, lam):
    """Newton steps for the mean hard-label logistic loss plus lam*||w||^2/2."""
    m, d = A.shape
    w = np.zeros(d)

    def objective(v):
        z = A @ v
        return np.mean(np.logaddexp(0, z) - y*z) + lam*(v@v)/2

    for _ in range(60):
        p = expit(A @ w)
        g = A.T @ (p-y) / m + lam*w
        if np.linalg.norm(g) < 1e-8:
            return w
        H = A.T @ ((p*(1-p))[:, None] * A) / m + lam*np.eye(d)
        step = np.linalg.solve(H, g)
        scale = 1.
        loss = objective(w)
        while objective(w-scale*step) > loss - 1e-4*scale*(g@step) + 1e-15:
            scale *= .5
        w -= scale*step
    raise ArithmeticError("ridge solver failed to converge")


def signal_check():
    rng = np.random.default_rng(28114)
    dims = (4, 6, 7, 8, 9, 10, 11, 12, 14, 18)
    graphs = [cycles([3]*4), cycles([12])]
    nodes, weights = hermgauss(80)
    weights /= np.sqrt(np.pi)
    true_scale = .65
    p0 = expit(2*true_scale*nodes)
    stein_factor = 2*true_scale*(weights @ (p0*(1-p0)))
    reps = 500
    risk = np.empty((4, 2, len(dims), reps))
    for rep in range(reps):
        X = rng.normal(size=(12, max(dims)))
        flip = rng.choice(12, 2, replace=False)
        for i, B in enumerate(graphs):
            hard = (B @ X[:, 0] > 0).astype(float)
            hard[flip] = 1-hard[flip]
            for j, d in enumerate(dims):
                A = B @ X[:, :d]
                soft = .2+.6*hard
                fits = [fit_edge_logits(A, soft), ridge_bt(A, hard, .03),
                        ridge_bt(A, soft, .03), ridge_bt(A, hard, .0001)]
                for k, w in enumerate(fits):
                    z = 2*np.linalg.norm(w)*nodes
                    risk[k,i,j,rep] = (weights @ np.logaddexp(0, z)) - stein_factor*w[0]
    for k, name in enumerate(["soft (.2,.8)", "hard ridge=.03", "soft ridge=.03", "hard ridge=1e-4"]):
        for i, B in enumerate(graphs):
            curve = np.median(risk[k,i], axis=1)
            print(f"signal {name:14} q={np.linalg.matrix_rank(B):2d} flips=2/12:", 
                  " ".join(f"{v:.4f}" for v in curve))
            if k == 0:
                diff = risk[k,i,dims.index(10)] - risk[k,i,dims.index(9)]
                boot = rng.choice(diff, (2000, reps))
                lo, hi = np.quantile(np.median(boot, axis=1), [.025, .975])
                print(f"  paired median NLL(10)-NLL(9)={np.median(diff):.4f}"
                      f" bootstrap95=[{lo:.4f},{hi:.4f}]")


if __name__ == "__main__":
    ring_check()
    controls()
    soft_bt()
    signal_check()
