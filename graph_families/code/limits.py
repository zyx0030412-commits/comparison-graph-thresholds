"""Supplementary deterministic checks after scoring; no evaluation labels or fits."""
import json
import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom
from common import RESULTS,dump,risk

def main():
    forecast_record=json.loads((RESULTS/"predictions.json").read_text())
    star=next(p for p in forecast_record["records"] if p["graph"]=="star" and p["law"]=="fair")
    d=np.array(star["grid"])
    exact=binom.cdf(d-1,59,.5)
    # A 3-cycle in two coordinates, with a fourth edge orthogonal to them.
    # For an added signed row of length c the ridge optimum has norm r
    # given by lambda*r = c*sigmoid(-c*r)/4. Before adding the coordinate
    # the row is zero and the null test NLL equals log(2).
    rows=[]
    for L in [10.,30.,100.,300.]:
        for c in [1.,2.]:
            def score(r):
                return np.log(4*r/c)+np.logaddexp(0.,c*r)-L
            r=brentq(score,1e-10,2*(L+1)/c)
            rows.append(dict(log_inverse_lambda=L,margin=c,norm=r,
                normalized_norm=c*r/L,normalized_risk=np.sqrt(np.pi)*c*risk(np.array([r]))/L))
    dump(RESULTS/"limits.json",dict(star_exact_integer_median=30,star_exact_grid_median=32,
        max_forecast_cdf_diff=max(abs(exact-star["cdf"])),quasi_path=rows))
if __name__=="__main__":
    main()

