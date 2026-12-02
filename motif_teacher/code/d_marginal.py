"""Rescore the finite-N Crofton predictor using the evaluation votes' realized joint marginal."""
from d_predict import *
def main():
    rows=[];probs=[]
    for m,N,k in product(range(3),NS,KS):
        D=contrasts(m); q=N*D.shape[1]; v=np.zeros(D.shape[1]+1)
        codes=2**np.arange(len(D));counts=np.zeros(2**len(D),dtype=int)
        for rep in range(400):
            rng=np.random.default_rng([51004,m,N,KS.index(k),rep])
            h=rng.standard_normal((N,D.shape[1],q))[:,:,0]
            votes=rng.random((N,len(D)))<expit(k*(h@D.T))
            counts+=np.bincount(votes@codes,minlength=len(counts))
        assert counts.sum()==N*400
        for ix,n in enumerate(counts):
            signs=np.where(ix&codes,1,-1)
            v+=n*volumes(m,signs)/counts.sum()
            probs.append([NAMES[m],N,k,''.join('+' if s>0 else '-' for s in signs),n])
        F=cdf(v,N)
        rows.append([NAMES[m],N,k,np.flatnonzero(F>=.5)[0]])
    pd.DataFrame(rows,columns=['motif','N','k','realized_independent']).to_csv(ROOT/'results/d_realized_marginal.csv',index=False)
    pd.DataFrame(probs,columns=['motif','N','k','orientation','count']).to_csv(ROOT/'results/d_realized_orientation_counts.csv',index=False)
if __name__=='__main__':main()

