"""Summarize saved predictions, paired cluster inference and both test sources."""
import csv
from collections import Counter, defaultdict
from design import *
from inference import peak

def readcsv(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def agreement(x,y):
    if x is None or y is None: return float(x!=y)
    return abs(x-y)/y
def aggregate(vals):
    valid=[x for x in vals if x is not None]
    return float(np.median(valid)) if len(valid)>len(vals)/2 else None
def csvout(name,rows):
    with (R/name).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
def main():
    summary=[]; curves=[]; forecasts=[]; effects=[]; decisions=[]; transitions=[]
    for model in read(R/'forecast_record.json')['models']:
        raw=np.load(DATA/f'risks_{model}.npz')
        pred=read(R/f'forecasts_{model}.json')
        for metric in raw.files:
            for fi,f in enumerate(FAMILIES):
                for k,protocol in enumerate(PROTOCOLS):
                    risk=raw[metric][fi,k]
                    data=peak(risk); vals=data['curve']
                    row=dict(model=model,target=metric,family=f,protocol=protocol,peak=data['peak'],candidate=data['candidate'])
                    row.update({col+'_'+part:n for col in ['left','right'] for part,n in zip(['delta','lo','hi'],data[col])})
                    summary.append(row)
                    meanrisk=risk.mean(-1)
                    for j,d in enumerate(GRID):
                        v=meanrisk[:,:,j]
                        curves.append(dict(model=model,target=metric,family=f,protocol=protocol,d=d,median=vals[j],mean=v.mean(),
                            p10=np.percentile(v,10),p90=np.percentile(v,90)))
                    rec=dict(model=model,target=metric,family=f,protocol=protocol,observed=data['peak'])
                    for method in ['rank','cone','pairs','nodes','connectivity','han']:
                        candidates=[a[method] for a in pred if a['family']==f and a['protocol']==protocol]
                        loc=aggregate(candidates)
                        rec[method]=loc;rec[method+'_error']=agreement(loc,data['peak']);rec[method+'_n_present']=sum(x is not None for x in candidates)
                    forecasts.append(rec)
            for protocol in PROTOCOLS:
                match=[r for r in forecasts if (r['model'],r['target'],r['protocol'])==(model,metric,protocol)]
                low,hi=match
                actual=[r['observed'] for r in match]; present=all(x is not None for x in actual)
                meanerr={m:np.mean([r[m+'_error'] for r in match]) for m in ['rank','cone','pairs','nodes','connectivity','han']}
                method='rank' if protocol=='soft' else 'cone'
                precise=all(r[method+'_error']<=.15 for r in match)
                order=present and actual[0]<actual[1]
                beats=(meanerr['rank']<min(meanerr['pairs'],meanerr['nodes'])) if protocol=='soft' else meanerr['cone']<meanerr['rank']
                check=bool(present and precise and beats and (protocol=='hard' or order))
                decisions.append(dict(model=model,target=metric,protocol=protocol,both_peaks=present,ordered=bool(order),
                                  within15=precise,beats_counts_or_rank=bool(beats),passed=check,
                                  **{m+'_mean_error':v for m,v in meanerr.items()}))
        statuses=readcsv(R/f'lp_{model}.csv')
        for f in FAMILIES:
            groups=defaultdict(list)
            for r in statuses:
                if r['family']==f: groups[r['block'],r['seed']].append(r)
            for event in ['recession','full']:
                first=[next((int(r['d']) for r in group if r['status'] in (('full','quasi') if event=='recession' else ('full',))),None) for group in groups.values()]
                median=next((int(d) for d in GRID if sum(x is not None and x<=d for x in first)>=len(first)/2),None)
                transitions.append(dict(model=model,family=f,event=event,grid_median=median,n=len(first),censored=sum(x is None for x in first),
                                        histogram=dict(Counter(str(x) for x in first))))
    csvout('peaks.csv',summary);csvout('curves.csv',curves);csvout('forecast_scores.csv',forecasts);csvout('criteria.csv',decisions)
    put(R/'transitions.json',transitions)
    r=read(R/'graph_check.json')['human']
    assert r['m']==r['q'] and r['both_shared']==0 and r['cycles']==0
    put(R/'decision.json',dict(utc=utc(),decision='mixed',human_train_identifiable=False,human_S=None,human_H=None,
          reason='forest; zero edges with both endpoints shared',rating_train_criteria=decisions))
if __name__=='__main__': main()

