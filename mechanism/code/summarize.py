"""Derive all decision quantities from the four instance tables."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R = Path("results")
families = ("4C3","C12","C3C9")


def encode(x):
    if isinstance(x,np.generic):
        return x.item()
    raise TypeError(type(x))


def write(condition, obj):
    (R/f"{condition}.json").write_text(json.dumps(obj, default=encode, allow_nan=False, indent=2)+"\n")


def counts(series):
    return {str(int(key)): int(n) for key,n in series.dropna().value_counts().sort_index().items()}


def decision(criteria):
    if all(criteria.values()):
        return "supported"
    return "mixed" if any(criteria.values()) else "unsupported"


def a_summary(df):
    groups, monotone, checks = [], [], {}
    for fam,ff in df.groupby("family",sort=False):
        atq = ff[ff.d==ff.q]
        for alpha,aa in atq.groupby("alpha"):
            med = ff[ff.alpha==alpha].groupby("d").loss.median()
            tallest = med.index[np.isclose(med,med.max(),rtol=0,atol=1e-12)].tolist()
            groups.append(dict(family=fam,alpha=alpha,n=len(aa),median_a=aa.a_norm.median(),
                               median_loss=aa.loss.median(),qualified=counts(aa.peak),
                               absent=aa.peak.isna().sum(),median_curve_maxima=tallest,
                               q_window=counts(aa.q_window_peak)))
        rho, adj = [], np.zeros(4,dtype=int)
        for _,tt in atq.groupby(["block","seed"]):
            tt = tt.sort_values("alpha")
            rho.append(spearmanr(tt.loss,tt.a_norm).statistic)
            adj += (np.diff(tt.loss)<0)&(np.diff(tt.a_norm)<0)
        zeros = ff[ff.alpha==1]
        zr = dict(max_head=zeros.head_norm.max(),max_a=zeros.a_norm.max(),
                  max_log2_error=abs(zeros.loss-np.log(2)).max())
        monotone.append(dict(family=fam,median_rho=np.median(rho),min_rho=min(rho),
                             strictly_monotone=int((np.array(rho)>.999999).sum()),
                             adjacent_decreases=adj.tolist(),trajectories=len(rho),**zr))
        checks[fam+"_monotonicity"] = np.median(rho)>=.9
        positive = [g for g in groups if g["family"]==fam and g["alpha"]<1]
        q = int(ff.q.iloc[0])
        checks[fam+"_location"] = all(g["median_curve_maxima"]==[q] and g["qualified"].get(str(q),0)>=20 for g in positive)
        checks[fam+"_zero"] = max(zr.values()) < 1e-8 and zeros.peak.isna().all()
    return dict(groups=groups,paired_monotonicity=monotone,criteria=checks,decision=decision(checks))


def b_summary(df):
    groups,checks = [],{}
    atq = df[df.d==df.q]
    for (fam,label),x in atq.groupby(["family","label"],sort=False):
        nq = (x.peak==x.q).sum()
        groups.append(dict(family=fam,label=label,n=len(x),peaks=x.peak.count(),peaks_at_q=nq,
                           peak_widths=counts(x.peak),median_loss=x.loss.median(),
                           min_b=x.b_norm.min(),max_b=x.b_norm.max(),q_window=counts(x.q_window_peak)))
        checks[fam+"_"+label] = (x.peak.isna().all() and x.b_norm.max()<1e-6
                                  if label=="oracle" else nq>=20 and x.b_norm.min()>1e-6)
    return dict(groups=groups,pooled=atq.groupby("label").loss.median().to_dict(),
                archive_max_abs_error=df.archive_max_abs_error.max(),criteria=checks,decision=decision(checks))


def hills(values,k):
    return k/np.log(values[...,-k:]/values[...,-k-1,None]).sum(axis=-1)


def c_summary(df):
    records,contrasts,checks = [],[],{}
    for fam,x in df.groupby("family",sort=False):
        q = int(x.q.iloc[0])
        n = x.projection_seed.nunique()
        draws = np.random.default_rng(41041).integers(n,size=(2000,n))
        for metric in ("null_loss","loss"):
            for k in (32,16,48,64):
                boot, pts = {},{}
                for d,y in x.groupby("d"):
                    vals = y.sort_values("projection_seed")[metric].to_numpy()
                    point = hills(np.sort(vals),k)
                    bs = hills(np.sort(vals[draws],axis=-1),k)
                    lo,hi = np.quantile(bs,[.025,.975])
                    records.append(dict(family=fam,metric=metric,d=d,offset=d-q,n=n,k=k,
                                        alpha=point,lo=lo,hi=hi,median_loss=np.median(vals),max_loss=vals.max()))
                    boot[d],pts[d] = bs,point
                    if metric=="null_loss" and k==32 and d==q:
                        checks[fam+"_center"] = .65<=point<=1.5 and lo<=1<=hi
                for d in (q-16,q+16):
                    lo,hi = np.quantile(boot[d]-boot[q],[.025,.975])
                    contrasts.append(dict(family=fam,metric=metric,k=k,offset=d-q,
                                          difference=pts[d]-pts[q],lo=lo,hi=hi))
                    if metric=="null_loss" and k==32:
                        checks[f"{fam}_flank_{d-q}"] = lo>0
    return dict(estimates=records,paired_flank_minus_center=contrasts,criteria=checks,decision=decision(checks))




if __name__=="__main__":
    for condition,fun,n in zip("ABC",(a_summary,b_summary,c_summary),(4800,2880,3072)):
        x = pd.read_csv(R/(condition + (".csv" if condition=="B" else ".csv.gz")))
        assert len(x)==n
        write(condition,fun(x))
