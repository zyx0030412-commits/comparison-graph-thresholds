import json
import numpy as np
from scipy.special import gamma
from scipy.stats import ks_2samp
from check_soft import OUT, risk

q,n,s,tau = 3,200000,1.,.7
k = np.hypot(s,tau)
rng = np.random.default_rng(19217)
G = rng.normal(size=(n,q,q))
u = rng.normal(size=(n,q))
a = s*G[:,:,0]+tau*u
direct = np.linalg.solve(G,a[...,None])[...,0]
rf = np.random.default_rng(19218)
pred = tau*rf.normal(size=(n,q))/abs(rf.normal(size=(n,1)))
pred[:,0] += s
loss = lambda w:risk(np.linalg.norm(w,axis=1),w[:,0]*s/k,k)
obs,forecast = loss(direct),loss(pred)
const = 2*tau/np.pi*gamma((q+1)/2)/gamma(q/2)
rows = dict(ks=ks_2samp(obs,forecast).statistic,obs=np.quantile(obs,[.5,.9]).tolist(),
            pred=np.quantile(forecast,[.5,.9]).tolist(),constant=const,
            tails={i:i*np.mean(obs>i) for i in [40,80]})
print(rows)
(OUT/"partial.json").write_text(json.dumps(rows,indent=2))
