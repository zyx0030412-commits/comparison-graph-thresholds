"""Conditional pivots, transfer, weighted cycles and assumption stress tests."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import chi2, kstest

OUT = Path(__file__).resolve().parents[1] / "results"
SEED = 48051
B = np.eye(5)[[0, 1, 2, 2, 2]] - np.eye(5)[[1, 2, 0, 3, 3]]
Y = np.array([.75, .65, .28, .61, .37])
U, S, VT = np.linalg.svd(B, full_matrices=False)
q = np.linalg.matrix_rank(B)
U, S, VT = U[:, :q], S[:q], VT[:q]


def bt_in_frame(frame, y):
    """Fit independent batched problems in orthonormal logit coordinates."""
    zcoords = np.zeros((len(frame), frame.shape[-1], 1))
    transpose = frame.swapaxes(1, 2)
    for _ in range(20):
        p = expit(frame @ zcoords)
        gradient = transpose @ (p-y[None, :, None])
        if np.max(np.abs(gradient)) < 1e-13:
            break
        hessian = transpose @ ((p*(1-p))*frame)
        zcoords -= np.linalg.solve(hessian, gradient)
    if np.max(np.abs(transpose @ (expit(frame @ zcoords)-y[None, :, None]))) > 1e-11:
        raise ArithmeticError("BT score did not converge")
    return zcoords


def sqnorm(x):
    return (x*x).sum(axis=(-2, -1))


def check():
    assert q == 3
    # B includes a parallel edge and an isolate. Add a weighted circulation.
    weights = np.array([1., 2., 4., 1., 3.])
    h = np.array([.04, .04, .04, 0., 0.])/weights
    z = B @ np.array([.4, -.8, 1.3, .7, 0.])
    def objective(t):
        return weights @ (np.logaddexp(0., z)-z*t)/weights.sum()
    err = abs(objective(Y+h)-objective(Y))
    assert err < 1e-14
    stats = dict(rank=int(q), weighted_cycle_loss_error=err,
                 unweighted_cycle_wrong_for_D=abs(objective(Y+h*weights)-objective(Y)),
                 logit_cycle_divergence=float(np.linalg.norm(B.T @
                    (weights*(expit(logit(Y)+h)-Y)))),
                 nonconstant_cycle_null_score=float(np.linalg.norm(B.T @ (np.array([.6,.6,.6,.5,.5])-.5))))
    assert stats["unweighted_cycle_wrong_for_D"] > .001
    assert stats["logit_cycle_divergence"] > .0001
    a = bt_in_frame(U[None], expit(B @ np.arange(5)*.2))[0, :, 0]/S
    assert np.max(np.abs(U @ (S*a) - B @ np.arange(5)*.2)) < 1e-12
    return stats


def pivots(rng):
    n = 8000
    coord = bt_in_frame(U[None], Y)[0]/S[:, None]
    rows = []
    for d in range(1, 7):
        G = VT @ rng.normal(size=(n, B.shape[1], d))
        A = (U*S) @ G
        if d < q:
            # QR is used solely to fit stable logit coordinates. Norm(Gw) is
            # norm(b_Q) for the polar frame, not norm of arbitrary QR parameters.
            frame, triangular = np.linalg.qr(A)
            w = np.linalg.solve(triangular, bt_in_frame(frame, Y))
            numerator = sqnorm(G @ w)
        else:
            optimum = U @ (S[:, None]*coord)
            w = np.linalg.pinv(A) @ optimum
            numerator = np.full(n, np.linalg.norm(coord)**2)
        statistic = numerator / sqnorm(w)
        nu = abs(d-q)+1
        cdf_err = kstest(statistic, chi2(df=nu).cdf).statistic
        rows.append(dict(d=d, df=int(nu), N=n, pivot_median=float(np.median(statistic)),
                         theory_median=chi2.median(nu), KS_D=cdf_err,
                         numerator_min=float(np.min(numerator)),
                         numerator_max=float(np.max(numerator))))
    return rows


def transfer(rng):
    n, d = 20000, 12
    A = B @ rng.normal(size=(n, B.shape[1], d))
    inv = np.linalg.pinv(A)
    cycle = np.array([1., 1., 1., 0., 0.])
    generator = np.array([[1., .6], [0., 1.], [1., -1.], [.7, 0.], [.2, 1.]])
    ans = {}
    for name, M in dict(node=B, edge=np.eye(len(B)), correlated=generator,
                        circulation=cycle[:, None]).items():
        perturb = M @ rng.normal(size=(n, M.shape[1], 1))
        increment = inv @ perturb
        response = sqnorm(increment)
        test_error = ((np.sqrt(2)*rng.normal(size=(n, 1, d)) @ increment)[:, 0, 0])**2
        predicted = np.sum(((U.T @ M)/S[:, None])**2)/(d-q-1)
        ans[name] = dict(predicted=predicted, observed=response.mean(),
                         se=response.std(ddof=1)/np.sqrt(n), test_mse=test_error.mean(),
                         test_se=test_error.std(ddof=1)/np.sqrt(n))
    return ans


def stress(rng):
    diff = rng.normal(0., np.sqrt(2), size=10000)
    dependent = logit(.5+.2*np.tanh(diff))/diff
    # One edge, d=6, B=(1,-1), h=1: E||w||²/t² is exact.
    biased = {str(t): float(logit(.5+t)**2/(2*(6-2)*t*t)) for t in (.1,.01,.001)}
    h = np.array([.4, -.3, .7, .2, -.6])
    errors = {}
    for t in [.1, .05, .025]:
        z_hat = (U @ bt_in_frame(U[None], .5+t*h)[0])[:, 0]
        errors[str(t)] = np.linalg.norm(z_hat-4*t*(U @ (U.T @ h)))
    p0 = expit(B @ np.array([.5, -.3, .1, .4, 0.]))
    F = p0*(1-p0)
    dz = U @ np.linalg.solve(U.T @ (F[:, None]*U), U.T @ h)
    t = 1e-5
    plus = U @ bt_in_frame(U[None], p0+t*h)[0]
    minus = U @ bt_in_frame(U[None], p0-t*h)[0]
    # Complementary rank-deficient Rademacher versus Gaussian node differences.
    rademacher = rng.choice([-1., 1.], size=(10000,2))
    p = .3
    votes = rng.binomial(1, p, size=(20000,8))
    return dict(compact_dependent_max_norm=np.abs(dependent).max(),
                compact_dependent_bound=.2/(.7*.3), rademacher_rank_zero=(rademacher[:,0]==rademacher[:,1]).mean(),
                one_edge_noncentered=biased, soft_cubic_errors=errors,
                nonnull_derivative_error=np.linalg.norm((plus-minus)[:, 0]/(2*t)-dz),
                variance_raw8=votes.mean(axis=1).var(), variance_duplicate8=votes[:,0].var(),
                predicted_raw8=p*(1-p)/8, unanimity=(votes.min(axis=1)==votes.max(axis=1)).mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = dict(check=check())
    if not args.check:
        rng = np.random.default_rng(SEED)
        result.update(seed=SEED, pivots=pivots(rng), transfer_draws=20000,
                      transfer=transfer(rng), stress=stress(rng))
        (OUT/"soft.json").write_text(json.dumps(result, indent=2)+"\n")
    else:
        print(result)
