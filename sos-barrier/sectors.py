"""Sectors of the moment matrices of bidegree (l, t-l) and their orbits under AGL(2,p)."""
import numpy as np
from numba import njit, prange
from engine import MS, rank_ms, isort
def lin(M,p):
    a,b,c,d=M;return np.array([((x*a+y*c)%p)*p+(x*b+y*d)%p for x in range(p) for y in range(p)])
@njit(parallel=True,cache=True)
def ent(P,Q,t,l,BN,w,repid,can,T3,out):
    n=len(P)
    for i in prange(n):
        a=np.zeros(t,np.int64);b=np.zeros(t,np.int64)
        for j in range(len(Q)):
            for s in range(l): a[s]=P[i,s];b[s]=Q[j,s]
            for s in range(l,t): a[s]=Q[j,s];b[s]=P[i,s]
            isort(a,t);isort(b,t);I=rank_ms(a,t,BN);J=rank_ms(b,t,BN);out[i,j]=T3[repid[w[I]],can[I],can[J]]
def wts(P,p):
    """weights (sum x, sum y, sum x^2, sum y^2, sum xy) mod p of point lists (rows)"""
    x=P//p;y=P%p;return np.stack([x.sum(1),y.sum(1),(x*x).sum(1),(y*y).sum(1),(x*y).sum(1)],1)%p
def code(W,p): return W@(p**np.arange(4,-1,-1))
def gens(p):
    T1=np.array([((x+1)%p)*p+y for x in range(p) for y in range(p)]);T2=np.array([x*p+(y+1)%p for x in range(p) for y in range(p)])
    return [T1,T2,lin((1,1,0,1),p),lin((1,0,1,1),p),lin((2,0,0,1),p)]
def sector_orbits(p,t,l):
    m=t-l;X=MS(p,l);Y=MS(p,m);A=X.a[:,:l].astype(np.int64);B=Y.a[:,:m].astype(np.int64) if m else np.zeros((1,0),np.int64)
    WA=wts(A,p);WB=wts(B,p) if m else np.zeros((1,5),np.int64)
    K=code((WA[:,None,:]-WB[None,:,:])%p,p);ks,first=np.unique(K.ravel(),return_index=True);ia,ib=np.unravel_index(first,K.shape)
    par={int(k):int(k) for k in ks}
    def f(x):
        while par[x]!=x: par[x]=par[par[x]];x=par[x]
        return x
    for g in gens(p):
        k2=code((wts(g[A[ia]],p)-(wts(g[B[ib]],p) if m else 0))%p,p)
        for a,b in zip(ks,k2): ra,rb=f(int(a)),f(int(b));par[max(ra,rb)]=min(ra,rb)
    orb={}
    for k in ks: orb.setdefault(f(int(k)),[]).append(int(k))
    return X,Y,A,B,WA,WB,K,orb
class Sector:
    def __init__(s,L,l,k,X,Y,A,B,K):
        i,j=np.nonzero(K==k);s.name=(l,k);s.l=l
        P=np.concatenate([A[i],B[j]],1) if B.shape[1] else A[i].copy();s.P=P;s.n=len(P)
        s.idx=np.zeros((s.n,s.n),np.int32);ent(P,P,L.t,l,L.BN,L.M.w,L.repid,L.can,L.T3,s.idx)
        assert (s.idx==s.idx.T).all()
    def ev(s,y): return y[s.idx]
