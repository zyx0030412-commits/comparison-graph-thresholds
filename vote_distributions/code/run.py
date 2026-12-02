"""Run from vote_distributions. part: check, calibration, forecast_record, heldout."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import csv
from itertools import product
import platform
import sys
import numpy as np
import scipy
from scipy.integrate import quad
from common import write_csv, geometry, fit, risk, separation
from model import CONDITIONS, OUT, ROOT, PROB, RANK, EDGES, forecast, digest, create, read, progress, utc
from observe import B, TRI, feasible, onset, replicate

def check():
    rng=np.random.default_rng(170320)
    assert np.linalg.matrix_rank(B)==RANK and B.shape==(36,36)
    types=list(product([-1,1],repeat=3))
    assert sum(len(set(s))==1 for s in types)==2
    for p in PROB:
        row=forecast(p,1)
        expected = list(map(float, [(1-p)/3, 1-p, p]))
        assert np.allclose([*row["cdf"][1:],row["infinity"]],expected,rtol=0,atol=1e-14)
    for s in types:
        assert feasible(TRI,np.array(s)) == (len(set(s))>1)
    block=np.kron(np.eye(2),TRI)
    s=np.array([1,1,1,-1,1,1])
    assert feasible(block,s)
    for _ in range(20):
        A=block @ rng.normal(size=(6,6))
        s=rng.choice([-1,1],size=6)
        hits=[feasible(A[:,:d],s) for d in range(1,5)]
        ref=[separation(geometry(A[:,:d])[0],(1+s)/2) != "finite" for d in range(1,5)]
        assert hits==ref==sorted(hits)
        assert onset(A,s,4)==next((i+1 for i,x in enumerate(hits) if x),None)
    maxgrad=0.
    discrepancy=0.
    for lam in (.0001,.01):
        for d in (1,3,6):
            w,_,grad,_=fit(geometry(A[:,:d]),(1+s)/2,lam,tol=1e-9)
            maxgrad=max(grad,maxgrad)
            sig=2**.5*np.linalg.norm(w)
            val=quad(lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)*np.logaddexp(0,sig*z),-np.inf,np.inf)[0]
            discrepancy=max(discrepancy,abs(val-risk(w)))
    assert maxgrad<1e-7 and discrepancy<1e-8
    create(OUT/"check.json",dict(passed=True,utc=utc(),python=platform.python_version(),
           numpy=np.__version__,scipy=scipy.__version__,dev_lp_checks=80,maxgrad=maxgrad,quadrature_error=discrepancy))

def collect(conditions, reps, heldout):
    rows,risks=[],[]
    for condition in conditions:
        for i in range(reps):
            record,curve=replicate(condition,i,heldout and i<96)
            rows.append(record)
            risks.extend(curve)
    name="heldout" if heldout else "calibration"
    write_csv(OUT/(name+".csv"),rows)
    if heldout:
        write_csv(OUT/"risk_runs.csv",risks)

def calibrate():
    assert read(OUT/"check.json")["passed"]
    collect(range(3),257,False)

def forecast_record():
    records={condition:forecast(p) for condition,p in zip(CONDITIONS,PROB)}
    with (OUT/"calibration.csv").open() as f:
        rows=list(csv.DictReader(f))
    medians=[]
    for condition in CONDITIONS[:3]:
        values=[float(x["T"]) for x in rows if x["condition"]==condition]
        assert len(values)==257
        medians.append(int(min(37,np.median(values))))
    constant=min(range(1,37),key=lambda d:sum(abs(d-t) for t in medians))
    result=dict(                records=records,calibration_medians=medians,constant=constant,rank=RANK,pair_count=EDGES,
                extension="CDF indexed by d=0..24; flat for finite d>=24, jumps to 1 at infinity.")
    create(OUT/"forecast_record.json",result)

def heldout():
    collect(range(3,6),769,True)

if __name__=="__main__":
    {"check":check,"calibration":calibrate,"forecast_record":forecast_record,"heldout":heldout}[sys.argv[1]]()

