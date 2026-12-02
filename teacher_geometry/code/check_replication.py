import json
import numpy as np
from scipy.stats import binom, ks_2samp
from check_soft import OUT, contrasts, GRAPHS, direct, law, risk

D = contrasts(GRAPHS["tail"],4)
rf,rl = np.random.default_rng(33721),np.random.default_rng(33722)
obs, pred = [],[]
for batch in range(16):
    w = direct(D,3,16000,rf)
    obs.extend(risk(np.linalg.norm(w,axis=1), w[:,0]))
    pred.extend(law(D,3,16000,rl))
observed,forecast = np.sort(obs),np.sort(pred)
index = binom.ppf([.025,.975],len(obs),.9).astype(int)
result = dict(n=len(obs), obs=np.quantile(observed,[.5,.9]).tolist(),
              pred=np.quantile(forecast,[.5,.9]).tolist(),obs_ci=observed[index].tolist(),
              pred_ci=forecast[index].tolist(),
              ks=ks_2samp((np.rint(observed*1e9)/1e9),(np.rint(forecast*1e9)/1e9)).statistic)
print(result)
(OUT/"replication.json").write_text(json.dumps(result,indent=2))
