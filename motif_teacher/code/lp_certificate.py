"""Phase-I LP feasibility via a squared-hinge merit function and explicit certificates."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve

def certified(Q):
    # Seek Qx >= 1. For the alternative, Q_J'y_J=0, y_J>0, rank(Q_J)=d
    # excludes every nonzero weakly feasible x. No objective tolerance decides a flag.
    n,d=Q.shape
    x=np.zeros(d); margin=np.zeros(n)
    for _ in range(42):
        if margin.min()>1e-8*max(1.,abs(margin).max()): return True
        active=margin<1.
        if active.sum()<d: return None
        V=Q[active]; slack=1.-margin[active]; grad=V.T@slack
        try:
            factor=cho_factor(V.T@V,check_finite=False)
            step=cho_solve(factor,grad,check_finite=False)
        except np.linalg.LinAlgError:
            return None
        # Projection onto the dual equality subspace, restricted to the active rows.
        projected=slack-V@step
        if projected.min()>1e-7*max(1.,abs(projected).max()):
            if np.max(abs(V.T@projected))<1e-9*np.linalg.norm(projected):
                return False
        direction=Q@step
        # If all margins can be made strictly positive on this line, exhibit a witness.
        positive=direction>0; negative=direction<0
        lower=np.max(-margin[positive]/direction[positive],initial=0.)
        upper=np.min(-margin[negative]/direction[negative],initial=np.inf)
        if upper>lower and np.all(margin[direction==0]>0):
            a=(lower+upper)/2 if np.isfinite(upper) else lower+1.
            trial=margin+a*direction
            if trial.min()>1e-8*max(1.,abs(trial).max()): return True
        # Convex piecewise-quadratic line search. The directional derivative is monotone.
        def derivative(a):
            return -np.maximum(0.,1-margin-a*direction)@direction
        if np.linalg.norm(step)<1e-10: return None
        t=1.; v=derivative(t)
        if v>1e-10:
            lo=0.; hi=1.
        elif v<-1e-10:
            lo=1.; hi=2.
            while derivative(hi)<-1e-10 and hi<128:
                lo=hi; hi*=2.
        else:
            x+=step; margin=Q@x; continue
        for _ in range(12):
            mid=(lo+hi)/2
            if derivative(mid)>0: hi=mid
            else: lo=mid
        x+=((lo+hi)/2)*step
        margin=Q@x
    return None

