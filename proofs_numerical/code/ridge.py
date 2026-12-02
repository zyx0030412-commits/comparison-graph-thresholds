"""Solve ridge stationarity without subtracting logistic tails near machine zero."""
import argparse
import json
from itertools import combinations
from math import log, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.linalg import null_space
from scipy.optimize import brentq, linprog
from scipy.special import expit

from cones import TRI, incidence

OUT = Path(__file__).resolve().parents[1] / "results"


def risk(r):
    # Integrate on the logit scale for large r to resolve the narrow correction.
    if r < 1.:
        f = lambda x: np.exp(-x*x/2)*np.logaddexp(0., -sqrt(2)*r*x)
        rem = sqrt(2/pi)*quad(f, 0, 13)[0]
    else:
        f = lambda x: np.exp(-(x/(2*r))**2)*np.logaddexp(0., -x)
        rem = quad(f, 0, 42)[0]/(sqrt(pi)*r)
    return r/sqrt(pi) + rem


def root_coordinate(c, m, k, offset=0.):
    # lambda*w = (c/m) sigmoid(-c*w-offset), with k=log(1/lambda).
    f = lambda w: log(w) + np.logaddexp(0., c*w+offset) - k - log(c/m)
    return brentq(f, 1e-200, (k+abs(offset)+abs(log(c/m))+20)/c)


def fixed_fits(k):
    lam = np.exp(-k)
    full = [root_coordinate(c, 2, k) for c in (2., 1.)]
    finite = brentq(lambda u: expit(u)-2/3+lam*u, -2., 2.)
    # D = [(1,0),(1,0),(-1,0),(.7,1)]; gamma=1 on the null of the first 3 rows.
    def second(u):
        return root_coordinate(1., 4, k, .7*u)
    u = brentq(lambda u: (3*expit(u)-2)/4+lam*(u-.7*second(u)), -2., 2.)
    return dict(full=full, quasi=[u, second(u)], finite=[finite])


def margin_sets(D):
    m, d = D.shape
    ids = []
    for j in range(m):
        b = np.zeros(m)
        b[j] = -1
        fit = linprog(np.zeros(d), A_ub=-D, b_ub=b, bounds=(None, None))
        if fit.status not in (0, 2):
            raise ArithmeticError(fit.message)
        if fit.success:
            ids.append(j)
    if not ids:
        return [], 0.
    fixed = np.delete(D, ids, axis=0)
    free = null_space(fixed) if len(fixed) else np.eye(d)
    constraints = D[ids] @ free
    # The min-norm feasible point is a projection onto its active equalities.
    opt_norm = np.inf
    for count in range(1, min(len(ids), free.shape[1])+1):
        for rows in combinations(range(len(ids)), count):
            v = np.linalg.lstsq(constraints[list(rows)], np.ones(count), rcond=None)[0]
            if np.min(constraints @ v) >= 1-1e-8:
                opt_norm = min(opt_norm, np.linalg.norm(v))
    if not np.isfinite(opt_norm):
        raise ArithmeticError("no max-margin certificate")
    return ids, 1/opt_norm


def nested_checks():
    rng = np.random.default_rng(48061)
    B = incidence(4, TRI+[(2, 3)])
    summary = dict(draws=64, onset_hist={}, changed_J=0, decreased_gamma=0)
    for _ in range(summary["draws"]):
        D = rng.choice([-1., 1.], (len(B), 1))*(B @ rng.normal(size=(4, 5)))
        old_ids, old_gamma, first = [], 0., None
        for d in range(1, 6):
            ids, gamma = margin_sets(D[:, :d])
            if ids and first is None:
                first = d
            summary["changed_J"] += int(bool(old_ids) and ids != old_ids)
            summary["decreased_gamma"] += int(gamma+1e-8 < old_gamma)
            old_ids, old_gamma = ids, gamma
        key = str(first)
        summary["onset_hist"][key] = summary["onset_hist"].get(key, 0)+1
    nongeneric = np.diag([1., .1])
    summary["nongeneric"] = [margin_sets(nongeneric[:, :d]) for d in [1, 2]]
    return summary


def local_variance():
    # Scalar design A=1, independent-of-noise evaluation at test A=1.
    train, test, lam = .75, .2, .17
    solve = lambda p: brentq(lambda w: expit(w)-p+lam*w, -5, 5, xtol=1e-15)
    R = lambda w: np.logaddexp(0., w)-test*w
    w = solve(train)
    s = expit(w)
    F = s*(1-s)
    H = F+lam
    variance = F/(2*H**2)
    shift = -(s-test)*F*(1-2*s)/(2*H**3)
    coeff = {}
    for t in [.01, .001, .0001]:
        coeff[str(t)] = ((R(solve(train+t))+R(solve(train-t)))/2-R(w))/t**2
    return dict(variance=variance, shift=shift, total=variance+shift, actual=coeff)


def check():
    designs = [np.diag([2., 1.]), np.array([[1.,0.],[1.,0.],[-1.,0.],[.7,1.]]),
               np.array([[1.],[1.],[-1.]])]
    ans = {}
    for (name, w), D in zip(fixed_fits(10).items(), designs):
        w = np.array(w)
        normgrad = np.linalg.norm(np.exp(-10)*w-D.T @ expit(-D @ w)/len(D))
        assert normgrad < 1e-12
        ids, gamma = margin_sets(D)
        ans[name] = dict(strictable=ids, gamma=gamma, kkt=normgrad)
    assert np.isclose(ans["full"]["gamma"], 2/sqrt(5))
    assert np.isclose(ans["quasi"]["gamma"], 1)
    assert not ans["finite"]["strictable"]
    assert abs(risk(0)-log(2)) < 1e-12
    return ans


def run():
    data = dict(check=check(), paths=[], nested=nested_checks(), eq7=local_variance())
    for k in [10, 30, 100, 300]:
        for kind, w in fixed_fits(k).items():
            r = np.linalg.norm(w)
            data["paths"].append(dict(k=k, kind=kind, w=w, norm_over_k=r/k, risk_over_k=risk(r)/k))
    c_values = [.001, sqrt(2)*.001]
    # When each column has coefficient .001 the two nested designs have these norms.
    finite_r = [root_coordinate(c, 1, log(1e4)) for c in c_values]
    data["finite_ridge_counterexample"] = dict(lam=1e-4, c=c_values, r=finite_r,
                                              risks=[risk(r) for r in finite_r])
    c_values = [1., 2., 3., 4.]
    data["eq8"] = []
    for lam in [.1, 1., 10.]:
        r = [brentq(lambda w: lam*w-c*expit(-c*w), 0., c/lam) for c in c_values]
        excess = [risk(w)-log(2) for w in r]
        data["eq8"].append(dict(lam=lam, max_excess=max(excess), bound=(max(c_values)/2)**2/(4*lam**2)))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        print(check())
    else:
        (OUT/"ridge.json").write_text(json.dumps(run(), indent=2)+"\n")
