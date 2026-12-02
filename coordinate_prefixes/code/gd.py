"""Plain full-batch GD in primal coordinates, with equivalent dual accumulation for wide heads."""
import numpy as np
from scipy.special import expit

def gd_path(A, Y, smax, steps):
    last=max(steps)
    A=np.ascontiguousarray(A)
    narrow=A.shape[1]<A.shape[0]//2
    state=np.zeros((A.shape[1] if narrow else A.shape[0],Y.shape[1]))
    if not narrow:
        gram = A @ A.T
    wanted=set(steps)
    factor=4/smax**2
    for step in range(last+1):
        if step in wanted:
            yield step, state.copy() if narrow else A.T@state
        if step==last:
            break
        z=(A if narrow else gram)@state
        update=Y-expit(z)
        state+=factor*(A.T@update if narrow else update)
