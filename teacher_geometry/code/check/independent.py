"""Independent numerical calculations for teacher-aligned and transverse directions."""
from pathlib import Path
import json
import math
import numpy as np
from numpy.linalg import norm
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar, linprog
from scipy.special import expit, logit
from scipy.stats import ks_2samp, kstest

out = Path(__file__).resolve().parents[2] / "results/check"
streams = np.random.SeedSequence(874013).spawn(7)
rng = [np.random.default_rng(ss) for ss in streams]
s, tau = .9, .8
root2 = math.sqrt(2)
B = 1 / math.sqrt(math.pi)
def half_mean(f):
    return quad(lambda z: root2*B*math.exp(-z*z/2)*f(z), 0, np.inf,
                epsabs=1e-13)[0]

def slope(vis, total):
    return 2*vis*half_mean(lambda z: expit(root2*total*z)*expit(-root2*total*z))

align = slope(s, math.hypot(s,tau))
nodes, weights = np.polynomial.legendre.leggauss(40)
nodes, weights = (nodes+1)/2, weights/2
def risk(length, first, A=align):
    length = np.atleast_1d(length)
    values = B*length - A*first
    for i in range(0,len(length),4096):
        part = slice(i,i+4096)
        upper_limit = np.minimum(12.,38/np.maximum(root2*length[part],1e-100))
        grid = upper_limit[:,None]*nodes
        corr = np.exp(-grid**2/2)*np.log1p(np.exp(-root2*length[part,None]*grid))
        values[part] += root2*B*upper_limit*(corr @ weights)
    return values

def clean_losses(logit_student, logit_teacher):
    return (expit(logit_teacher)*np.logaddexp(0,-logit_student)
            +expit(-logit_teacher)*np.logaddexp(0,logit_student))

def fresh_pairs():
    x = rng[0].normal(0,root2,(400000,3))
    loss = clean_losses(x[:,:2]@[.6,-1.1], x[:,[0,2]]@[s,tau])
    theory = risk(norm([.6,-1.1]),.6)[0]
    return dict(theory=theory, observed=loss.mean(), se=loss.std(ddof=1)/math.sqrt(len(x)))

y = np.array([.8,.7,.25])
a = logit(y)/root2
r = 1.3

def restricted_amplitude(direction):
    # Directions are unit vectors in the last two matching-edge coordinates.
    low, high = np.full(len(direction),-8.), np.full(len(direction),8.)
    for _ in range(44):
        mid = (low+high)/2
        gradient = ((expit(root2*mid[:,None]*direction)-y[1:])*direction).sum(axis=1)
        low = np.where(gradient < 0, mid, low)
        high = np.where(gradient >= 0, mid, high)
    return (low+high)/2

def fixed_matrix(gen, n, d):
    G = np.empty((n,3,d))
    G[:,:,0] = [r,0,0]
    G[:,:,1:] = gen.standard_normal((n,3,d-1))
    return G

def compare_joint():
    result = {}
    direct_gen, law_gen = [np.random.default_rng(x) for x in streams[1].spawn(2)]
    for d in [2,5]:
        n = 40000
        G = fixed_matrix(direct_gen,n,d)
        scores = np.broadcast_to(a,(n,3)).copy()
        if d == 2:
            direction = G[:,1:,1] / norm(G[:,1:,1],axis=1)[:,None]
            scores[:,1:] = restricted_amplitude(direction)[:,None]*direction
        head = (np.linalg.pinv(G)@scores[:,:,None])[:,:,0]
        true_length, true_first = norm(head,axis=1), head[:,0]
        actual = [true_length,true_first,risk(true_length,true_first)]
        transverse = norm(a[1:])
        if d == 2:
            angle = law_gen.uniform(0,2*math.pi,n)
            transverse = abs(restricted_amplitude(np.c_[np.cos(angle),np.sin(angle)]))
        H = transverse/np.sqrt(law_gen.chisquare(abs(d-3)+1,n))
        residual = a[0]-H*law_gen.normal(size=n)
        J = law_gen.chisquare(d-3,n) if d>3 else 0.
        def diagnostics(den):
            length, first = np.hypot(H,residual/np.sqrt(den)), r*residual/den
            return [ks_2samp(u,v).statistic for u,v in
                    zip(actual,[length,first,risk(length,first)])]
        result[d] = dict(ks=diagnostics(r*r+J))
        if d>3:
            result[d]["ks_without_J"] = diagnostics(r*r)
    return result

def tail_summary(loss, thresholds, constant):
    return dict(constant=constant, observed={x:x*np.mean(loss>x) for x in thresholds})

def transverse_tails():
    G = fixed_matrix(rng[2],300000,3)
    head = np.linalg.solve(G,np.broadcast_to(a,(len(G),3))[:,:,None])[:,:,0]
    constant = root2*B**2*norm(a[1:])*half_mean(lambda z:math.hypot(1,z/r))
    square = tail_summary(risk(norm(head,axis=1),head[:,0]),[40,80],constant)
    score = logit(.75)/root2
    head1 = score/rng[2].normal(size=len(G))
    return dict(square=square,rank1=tail_summary(risk(abs(head1),head1),[60],root2*B**2*abs(score)))

def missing_coordinate():
    n, q = 180000, 2
    G = rng[3].normal(size=(n,q,q))
    oracle_score = s*G[:,:,0] + tau*rng[3].normal(size=(n,q))
    head = np.linalg.solve(G,oracle_score[:,:,None])[:,:,0]
    oblique = (head-[s,0]) @ np.array([1.,2.]) / (tau*math.sqrt(5))
    constant = 2*tau*B**2*math.gamma(1.5)
    return dict(ks=kstest(oblique,"cauchy").statistic,
                tail=tail_summary(risk(norm(head,axis=1),head[:,0]),[50,100],constant))

def differences(x,edges):
    return x[:,edges[:,0],...] - x[:,edges[:,1],...]

def fitted_distance(x,sign,edges):
    # The true projection is blockwise averaging on its equality partition.
    # Enumerate the five (unordered) partitions of {0,1,2} in node space.
    best = ((x-x.mean(axis=1,keepdims=True))**2).sum(axis=1)
    candidates = [x]
    for i,j in [(0,1),(1,2),(2,0)]:
        z = x.copy()
        z[:,[i,j]] = x[:,[i,j]].mean(axis=1,keepdims=True)
        candidates.append(z)
    for z in candidates:
        feasible = (sign*differences(z,edges)>=0).all(axis=1)
        best = np.minimum(best,np.where(feasible,((x-z)**2).sum(axis=1),np.inf))
    return best.mean()/2

def any_recession(signed):
    # Normalize sum of nonnegative margins to 1; no coefficient box.
    d = signed.shape[1]
    ans = linprog(np.zeros(d),A_ub=-signed,b_ub=np.zeros(len(signed)),
                  A_eq=signed.sum(axis=0)[None,:],b_eq=[1.],bounds=(None,None),method="highs")
    if ans.status not in (0,2):
        # Stiemke's alternative: a strictly positive multiplier annihilating
        # all columns certifies that every weak improvement is identically zero.
        # Require an actual certificate; never score an unknown status as a miss.
        dual = linprog(np.ones(len(signed)),A_eq=signed.T,b_eq=np.zeros(d),
                       bounds=(1,None),method="highs-ipm")
        if dual.success and min(dual.x)>.99 and norm(signed.T@dual.x,np.inf)<1e-6:
            return False
        ans = linprog(np.zeros(d),A_ub=-signed,b_ub=np.zeros(len(signed)),
                      A_eq=signed.sum(axis=0)[None,:],b_eq=[1.],
                      bounds=(None,None),method="highs-ipm",options={"presolve":False})
        if ans.status not in (0,2):
            raise ValueError(ans.message)
    if ans.success and (min(signed @ ans.x)<-1e-6 or abs(sum(signed @ ans.x)-1)>1e-6):
        raise ValueError("invalid LP witness")
    return ans.success

def phase():
    pred, check = [np.random.default_rng(ss) for ss in streams[4].spawn(2)]
    rows = []
    for name, edges in [("triangle",[(0,1),(1,2),(0,2)]),
                        ("parallel",[(0,1),(1,2),(0,1)])]:
        edges = np.array(edges)
        for kappa in [0.,1.5]:
            h, g = pred.normal(size=(2,60000,3))
            sign = np.where(pred.random((len(h),3))<expit(kappa*differences(h,edges)),1,-1)
            objective = lambda t:fitted_distance(g-t*h,sign,edges)
            opt = minimize_scalar(objective,bounds=(-6.,6.),method="bounded")
            entry = dict(graph=name,kappa=kappa,alpha=opt.fun,t=opt.x,at_zero=objective(0))
            if kappa:
                q = 64
                widths = [math.floor(q*(opt.fun-.15)),math.ceil(q*(opt.fun+.15))]
                count = np.zeros(2,dtype=int)
                for _ in range(64):
                    x = check.normal(size=(32,3,widths[1]))
                    A = differences(x,edges)
                    signs = np.where(check.random(A.shape[:2])<expit(kappa*A[:,:,0]),1,-1)
                    signed = (signs[:,:,None]*A).reshape(-1,widths[1])
                    count += [any_recession(signed[:,:d]) for d in widths]
                entry.update(widths=widths,hits=count.tolist())
            rows.append(entry)
    return rows

def finite_cone():
    gen = rng[5]
    z = gen.normal(size=(40000,3))
    # A second Gaussian column admits a common sign of its third component
    # and the sum of its first two, exactly when h-adjustment is feasible.
    hit = ((z[:,0]+z[:,1])*z[:,2] >= 0).mean()
    h = np.array([1.,-1.,0.])
    delta = []
    for g in gen.normal(size=(300,3)):
        target = min(0,(g[0]+g[1])/root2)**2+min(0,g[2])**2
        obj = lambda t:norm(np.minimum(g-t*h,0))**2
        ans = minimize_scalar(obj,method="bounded",bounds=(-20.,20.),options=dict(xatol=1e-12))
        delta.append(abs(ans.fun-target))
    return dict(hit=hit,max_error=max(delta))

def clean_ridge():
    k = 240.
    x = root2*rng[6].normal(size=(300000,2))
    rows = []
    for d in [1,2]:
        b = math.sqrt(d)
        # margin m solves log(m) + softplus(m) = k + 2 log(b).
        m = brentq(lambda z:math.log(z)+np.logaddexp(0,z)-k-2*math.log(b),1.,2*k)
        student = x[:,:d].sum(axis=1)*m/b**2
        rows.append(dict(d=d,margin=m,limit=B/b-slope(2.,2.)/b**2,
                         null_limit=B/b, clean=clean_losses(student,2*x[:,0]).mean()/k,
                         null=clean_losses(student,np.zeros(len(x))).mean()/k))
    return rows

if __name__=="__main__":
    results = {}
    for label, fn in zip(["A1","A2","A3","A4","B1","B2","B3"],
                         [fresh_pairs,compare_joint,transverse_tails,missing_coordinate,
                          phase,finite_cone,clean_ridge]):
        results[label] = fn()
        print(label,results[label],flush=True)
        (out/"independent.json").write_text(json.dumps(results,indent=2),encoding="utf8")
