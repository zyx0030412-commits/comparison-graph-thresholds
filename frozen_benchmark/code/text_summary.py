"""Summarize instance forecasts and paired risk changes."""
from pathlib import Path
import json
import sys
import pandas as pd

R=Path(__file__).resolve().parents[1]/"results"
sys.path.insert(0,str(R.parents[1]/"code/replay"))
from compare_records import compare_frame

focus=["4C3","C12","C3C9"]
contrasts=["4C3","C12","2C6","C3C9"]
conditions=[("smooth",0.),("raw8",.0001),("hard",.0001)]
colors={"4C3":"#196b8a","C12":"#b45232","2C6":"#6d669e","C3C9":"#58815b"}
titles={"oracle":"Oracle probabilities","smooth":"Smoothed single vote","raw8":"Eight raw votes","hard":"Single hard vote"}


def main():
    e=pd.read_csv(R/"predictor_errors.csv")
    c=json.loads((R/"text_criteria.json").read_text())
    rows=[]
    for p,lam in conditions:
        subset=e[(e.protocol==p)&(e.ridge==lam)]
        for group,families in [("heldout",focus)]+[(f,[f]) for f in contrasts]:
            for rule,r in subset[subset.family.isin(families)].groupby("rule"):
                pos=r.known&r.obs.notna()
                neg=r.known&r.obs.isna()
                rows.append(dict(protocol=p,ridge=lam,group=group,rule=rule,n=len(r),
                                 observed_peaks=int(pos.sum()),observed_absent=int(neg.sum()),unknown=int((~r.known).sum()),
                                 median_rel_error=r.loc[pos,"rel_error"].median(),available=int(r.available.sum()),
                                 misses=int((pos&r.pred.isna()).sum()),false_positive=int((neg&r.pred.notna()).sum()),
                                 correct_absence=int((neg&r.available&r.pred.isna()).sum()),
                                 correct_sign=int(r.correct_sign.sum()),median_pred_delta=r.pred_delta.median(),
                                 median_observed_delta=r.observed_delta.median()))
    compare_frame(R/"baseline_summary.csv",rows)
    cols=["family","protocol","ridge","split","known","candidate","peak","shoulders","prominences","delta"]
    compare_frame(R/"criteria_summary.csv",pd.DataFrame(c)[cols])

if __name__=="__main__":
    main()
