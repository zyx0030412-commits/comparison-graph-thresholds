"""Independent raw, uncompressed LP at the two bracketing widths for design 0 in each cell."""
from d_lp import *
def raw_lp(A,d):
    if d==0:return False
    X=A[:,:d]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        for method in ('highs-ipm','highs-ds'):
            prob=linprog(np.zeros(d),A_ub=-X,b_ub=np.zeros(len(X)),A_eq=X.sum(0)[None,:],b_eq=[1.],
                         bounds=(None,None),method=method,options={'threads':1,'presolve':True})
            if prob.status in (0,2):return prob.status==0
    raise ArithmeticError((d,prob.message))
def main():
    rows=[]
    for m,N,k in product(range(3),NS,KS):
        f=ROOT/'tmp'/f'd_{m}_{N}_{KS.index(k)}_000.csv'
        with f.open() as stream:v=int(next(csv.reader(stream))[4])
        D=contrasts(m); q=N*D.shape[1]
        rng=np.random.default_rng([51004,m,N,KS.index(k),0])
        G=rng.normal(size=(N,D.shape[1],q))
        signs=np.where(rng.random((N,len(D)))<expit(k*(G[:,:,0]@D.T)),1,-1)
        A=(signs[:,:,None]*(D@G)).reshape(-1,q)
        low=raw_lp(A,v-1);high=raw_lp(A,v) if v<=q else False
        assert not low and high==(v<=q),(m,N,k,v,low,high)
        rows.append([NAMES[m],N,k,0,v,int(low),int(high)])
    with (ROOT/'results/direct_lp.csv').open('w',newline='') as f:
        dst=csv.writer(f);dst.writerow(['motif','N','k','rep','T','hit_previous','hit_T']);dst.writerows(rows)
    print('PASS 45 raw LP brackets')
if __name__=='__main__': main()

