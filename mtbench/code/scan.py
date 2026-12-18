"""Correct prefix scan for the sample-wise hard-label sweep.

Before the projected difference matrix A[:m] (m votes, d columns) reaches full column rank d,
separability (exists w with A w >= 0, A w != 0) is NOT monotone in m: a new conflicting vote can
make a component strongly connected (finite but non-unique estimate), and the next vote that opens a
new component makes it separable again. Once rank(A[:m]) = d, A w != 0 for every w != 0, so the
separating set is {w != 0 : A[:m] w >= 0}, which shrinks as rows are added: separability is
monotone from the full-rank point on. Hence: check every prefix up to the full-rank point, then bisect.

Endpoints:
  m_star   = first prefix with a finite estimate, possibly nonunique;
  m_unique = min{m : rank(A[:m]) = d and A[:m] not separable} (added after the forecasts: first finite AND unique estimate).
"""
import warnings
import numpy as np
from scipy.optimize import nnls, linprog
from separation import independent_lp, lp


def rank_of(a):
    if len(a) == 0:
        return 0, np.zeros(0)
    s = np.linalg.svd(a, compute_uv=False)
    return int(np.sum(s > s[0]*1e-12)), s


def sep(a):
    """separation.fast (Stiemke alternative) with the slow dense-simplex fallback replaced by the
    inequality-form LP (d variables), then separation.lp as last resort. Returns (bool, method)."""
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    rank = int(np.sum(s > s[0]*1e-12)) if len(s) else 0
    if rank == 0:
        return False, 'rank0'
    if rank == len(a):
        return True, 'rows_independent'
    u = u[:, :rank]
    try:
        weights = 1 + nnls(u.T, -u.sum(axis=0), maxiter=4*len(a))[0]
        margin = u @ (u.T @ weights)
        if min(weights-margin) > 1e-6:
            return False, 'stiemke'
        if max(margin) > 1e-7 and min(margin) >= -1e-10*max(margin):
            return True, 'stiemke'
    except (RuntimeError, np.linalg.LinAlgError):
        pass
    try:
        return bool(independent_lp(a)), 'independent_lp'
    except ArithmeticError:
        pass
    for meth in ('highs-ds', 'highs-ipm'):     # same inequality-form LP, other HiGHS solvers
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            o = linprog(np.zeros(a.shape[1]), A_ub=-a, b_ub=np.zeros(len(a)), A_eq=a.sum(axis=0)[None, :], b_eq=[1.],
                        bounds=(None, None), method=meth)
        if o.status in (0, 2):
            return bool(o.status == 0), 'independent_lp_'+meth
    return bool(lp(a)), 'lp'


def full_rank_point(A, d):
    """Smallest m with rank(A[:m]) = d (rank is monotone in m), or None."""
    M = len(A)
    if rank_of(A)[0] < d:
        return None
    lo, hi = d-1, M                    # rank(A[:lo]) < d <= rank(A[:hi])
    while hi-lo > 1:
        mid = (lo+hi)//2
        if rank_of(A[:mid])[0] >= d: hi = mid
        else: lo = mid
    return hi


def scan(A, d, verify=False, verify_tail=20, verify_step=10, crosscheck=True):
    """A: M x d signed differences. Returns dict with m_star, m_unique, m_full and diagnostics.
    verify: also test every prefix in [m_full, m_unique + verify_tail] and every verify_step-th
    prefix after it (monotonicity check after full rank)."""
    M = len(A)
    methods = {}
    def S(m):
        r, how = sep(A[:m]); methods[how] = methods.get(how, 0)+1
        return r
    m_full = full_rank_point(A, d)
    upto = (m_full-1) if m_full is not None else M
    pre = np.array([S(m) for m in range(1, upto+1)], bool)      # every prefix before full rank
    nonsep_pre = [int(m) for m in np.flatnonzero(~pre)+1]
    back = int(np.sum(~pre[:-1] & pre[1:])) if len(pre) > 1 else 0   # finite -> separable again
    out = dict(M=M, d=d, m_full=m_full, nonsep_before_full=nonsep_pre, switch_back=back,
               nonmonotone=bool(back > 0))
    if m_full is None:
        m_unique = None
    elif not S(M):
        lo, hi = m_full-1, M
        if not S(m_full):
            hi = m_full
        else:
            lo = m_full
            while hi-lo > 1:
                mid = (lo+hi)//2
                if S(mid): lo = mid
                else: hi = mid
        m_unique = hi
    else:
        m_unique = None
    m_star = nonsep_pre[0] if nonsep_pre else m_unique
    out.update(m_star=m_star, m_unique=m_unique)
    if m_full is not None:
        sd_full = rank_of(A[:m_full])[1]
        sd_prev = rank_of(A[:m_full-1])[1]
        out['sv_rel_at_full'] = float(sd_full[d-1]/sd_full[0])
        out['sv_rel_before_full'] = float(sd_prev[d-1]/sd_prev[0]) if len(sd_prev) >= d else 0.
    if crosscheck:      # independent inequality LP at every decision boundary
        pts = set()
        for m in nonsep_pre: pts |= {m-1, m, m+1}
        if m_unique is not None: pts |= {m_unique-1, m_unique}
        if m_full is not None: pts |= {m_full-1, m_full}
        pts = sorted(p for p in pts if 1 <= p <= M)
        bad = []
        for p in pts:
            r1 = sep(A[:p])[0]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    r2 = bool(independent_lp(A[:p]))
                except ArithmeticError:
                    r2 = None
            if r2 is not None and r1 != r2:
                bad.append(p)
        out['crosscheck_points'] = len(pts); out['crosscheck_disagree'] = bad
    if verify and m_full is not None:
        end = M if m_unique is None else min(M, m_unique+verify_tail)
        dense = list(range(m_full, end+1))
        sparse = list(range(end+verify_step, M+1, verify_step))
        vals = [(m, S(m)) for m in dense+sparse]
        # after full rank: separable before m_unique, not separable from m_unique on
        viol = [m for m, s in vals if (m_unique is None and not s) or
                (m_unique is not None and s != (m < m_unique))]
        out['verify_checked'] = len(vals); out['verify_violations'] = viol
    out['methods'] = methods
    return out
