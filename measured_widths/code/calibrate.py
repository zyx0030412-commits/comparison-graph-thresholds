import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/"results"
def get(name):
    return json.loads((R/name).read_text())
def save(name,obj):
    (R/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def nearest(x,grid):
    # search midpoints, choose lower neighbor on ties, including decimal scales.
    return grid[np.searchsorted((grid[:-1]+grid[1:])/2,x-1e-12)]
def estimate(x,coef,grid):
    return nearest(np.atleast_1d(x)*coef,grid)
def errors(p,t):
    p,t=np.broadcast_arrays(np.asarray(p,float),np.asarray(t,float))
    out=np.ones(p.shape)
    valid=np.isfinite(p)&np.isfinite(t)
    out[valid]=abs(p[valid]-t[valid])/t[valid]
    out[np.isinf(p)&np.isinf(t)]=0
    return out
def entries(dataset,f):
    if dataset=="prism":
        for r in f["records"]:
            for j,s in enumerate(r["rows"]):
                yield {**{k:r[k] for k in ("unit","q","rank","m","n","active","iso","hist")} ,**s,
                       "peaks":r["peaks"],"seedpeaks":[col[j] for col in r["seedpeaks"]],"block":-1}
    else:
        locs={r["q"]:[k["peak"] for k in r["peaks"]] for r in f["designs"]}
        for r in f["records"]:
            yield {**r,"peaks":locs[r["q"]]}
def raw(rule,r):
    return {"const":1.,"log":np.log(r["m"]),"pairs_cal":r["m"],"nodes_cal":r["n"]}[rule]
def main():
    all_rules={}
    for dataset in ("prism","multi"):
        for tag in ("05","15"):
            f=get(f"dev_{dataset}_{tag}.json")
            rules={}
            for target in ("t","peak"):
                grid=np.arange(1,max(f["grid"])+1) if target=="t" else np.array(f["grid"])
                rows=list(entries(dataset,f))
                if target=="peak":
                    rows=list({r["unit"]:r for r in rows}.values())
                y=np.array([r["t"] if target=="t" else r["peaks"][1] for r in rows],dtype=float)
                if target=="t":y[np.isnan(y)]=np.inf
                rules[target]={}
                for rule in ("const","log","pairs_cal","nodes_cal"):
                    x=np.array([raw(rule,r) for r in rows])
                    choices=np.arange(1,grid[-1]+1) if rule=="const" else np.arange(10,1281 if rule=="log" else 81)/40
                    def key(c):
                        err=errors(estimate(x,c,grid),y)
                        return (np.median(err),abs(c-1),c)
                    best=min(choices,key=key)
                    rules[target][rule]=float(best)
            all_rules[f"{dataset}_{tag}"]=rules
    save("calibration.json",all_rules)
if __name__=="__main__":
    main()
