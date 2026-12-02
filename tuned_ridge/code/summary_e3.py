"""User-level peak rates and errors on the two PRISM controls."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import norm

R = Path(__file__).resolve().parents[1] / "results"
rows=json.loads((R/"e3_users.json").read_text())
def wilson(k,n):
    z=norm.ppf(.975)
    center=(k+z*z/2)/(n+z*z)
    delta=z*np.sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return [max(0.,center-delta),min(1.,center+delta)]
out={}
for i in range(-1,5):
    batch=[r for r in rows if r["perm"]==i]
    k=sum(r["peak"] is not None for r in batch)
    out[i]=dict(k=k,n=len(batch),ci=wilson(k,len(batch)))
decisions=np.array([[r["peak"] is not None for r in rows if r["index"]==u and r["perm"]>=0] for u in range(128)])
assert decisions.shape==(128,5)
users=decisions.mean(1)
idx=np.random.default_rng(81031).integers(128,size=(5000,128))
out["pooled"]=dict(k=int(decisions.sum()),n=decisions.size,ci=np.quantile(users[idx].mean(1),[.025,.975]).tolist())
out["majority"]=dict(k=int(sum(users>.5)),n=128,ci=wilson(sum(users>.5),128))
perms=[r for r in rows if r["perm"]>=0]
for method in ["lp","graph"]:
    out[method]={}
    for name,batch in [("all",perms),("with_peak",[r for r in perms if r["peak"] is not None])]:
        out[method][name]=float(np.median([r[method+"_error"] for r in batch]))
out["missing_onsets"]=sum(r["lp"] is None for r in perms)
out["test_range"]=[min(r["n_test"] for r in rows),max(r["n_test"] for r in rows)]
(R/"e3_summary.json").write_text(json.dumps(out,indent=2))
