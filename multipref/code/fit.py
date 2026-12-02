"""Shared double precision optimizers and separation diagnostics."""
import numpy as np
import warnings
from scipy.linalg import solve
from scipy.optimize import OptimizeWarning, linprog
from scipy.special import expit


def geometry(A):
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    keep = s > s[0] * 1e-12
    return u[:, keep], s[keep], vt[keep]


def separation(A, y):
    """Find recession directions, requiring zero motion on interior targets."""
    boundary = (y == 0) | (y == 1)
    if not np.any(boundary):
        return "finite"
    D = A[boundary] * (2*y[boundary, None] - 1)
    E = A[~boundary]
    options = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9, "threads": 1}
    warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads.*",category=OptimizeWarning)
    def lp_solve(objective,**constraints):
        result=linprog(objective,method="highs",options=options,**constraints)
        if result.status==4:
            result=linprog(objective,method="highs-ipm",options={**options,"presolve":False},**constraints)
        return result
    if np.all(boundary):
        strict = lp_solve(np.zeros(A.shape[1]), A_ub=-D, b_ub=-np.ones(len(D)),bounds=(None,None))
        if strict.success:
            return "full"
        if strict.status != 2:
            raise RuntimeError(strict.message)
    # Write the direction as vplus - vminus to bound its L1 norm.
    C = np.column_stack((D, -D))
    eq = np.column_stack((E, -E)) if len(E) else None
    lp = lp_solve(-C.sum(axis=0), A_ub=np.vstack((-C, np.ones(C.shape[1]))),
                 b_ub=np.r_[np.zeros(len(C)), 1.0], A_eq=eq,
                 b_eq=np.zeros(len(E)) if len(E) else None)
    if not lp.success:
        raise RuntimeError(lp.message)
    return "quasi" if -lp.fun > 1e-8 else "finite"


def fit(g, y, lam=0.0, tol=2e-10, limit=80, start=None):
    """Newton in the orthonormal column space, using a diagonal ridge penalty."""
    u, s, vt = g
    n = len(y)
    c = np.zeros(len(s)) if start is None else start.copy()
    diag = n * lam / s**2
    def value(z, b):
        return np.sum(np.logaddexp(0., z)-y*z) + .5*np.dot(diag*b, b)
    for k in range(limit):
        z = u @ c
        p = expit(z)
        h = u.T @ (p-y) + diag*c
        grad = np.linalg.norm(s*h)/n
        if grad < tol and np.linalg.norm(h)/n < tol:
            return vt.T @ (c/s), value(z, c)/n, grad, c
        H = u.T @ ((p*expit(-z))[:, None] * u)
        H.flat[::len(s)+1] += diag
        step = solve(H, h, assume_a="pos")
        dz = u @ step
        step_length = 1.
        loss = value(z, c)
        descent = h @ step
        while value(z-step_length*dz, c-step_length*step) > loss - 1e-4*step_length*descent + 1e-13*n:
            step_length *= .5
            if step_length < 1e-14:
                raise ArithmeticError("line search stalled")
        c -= step_length*step
    raise ArithmeticError("BT solver exceeded iteration limit")

