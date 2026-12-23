import numpy as np, sys, itertools as it, time
from engine import *
from math import factorial
def basis(E,r,n,L):
    """columns spanning im E, first = Haar average, others in ker n"""
    d=L.d;t=L.t;y=np.zeros(L.nc);rng=np.random.default_rng(0)
    from collections import Counter
    # Haar: E[z_I zbar_J]=delta prod I!/(d..(d+t-1)); class average = same over class
    A=L.M.a;num=np.zeros(L.nc);den=np.zeros(L.nc)
    denom=np.prod([d+i for i in range(t)],dtype=float)
    for i in range(L.M.n):
        c=L.T3[L.repid[L.M.w[i]],L.can[i],L.can[i]]
        if num[c]==0:
            v=1
            for x in Counter(A[i].tolist()).values(): v*=factorial(x)
            num[c]=v/denom
    # classes containing diagonal pairs contain only diagonal pairs
    h=num
    U,s,V=np.linalg.svd(E,full_matrices=False) if len(E)<1500 else (None,None,None)
    if U is None:
        G=E@rng.normal(size=(len(E),r+15));U,s,_=np.linalg.svd(G,full_matrices=False)
    B=U[:,:r]
    q=n@B;B=B-np.outer(h,q);  # n.h=1
    U,s,_=np.linalg.svd(B,full_matrices=False);B=U[:,:r-1]
    return h,B
def monos(L,l,k):
    """pairs (A,B), |A|=l,|B|=t-l, w(A)-w(B)=k"""
    p=L.p;X=MS(p,l);Y=MS(p,L.t-l);wx=np.array([dec(c,p) for c in X.w]);k=np.array(k)
    by={}
    for j,c in enumerate(Y.w): by.setdefault(int(c),[]).append(j)
    out=[]
    for i in range(X.n):
        for j in by.get(enc((wx[i]-k)%p,p),[]): out.append((i,j))
    return X,Y,np.array(out,int).reshape(-1,2)
@njit(parallel=True,cache=True)
def entries(P1,P2,t,l,BN,w,repid,can,T3):
    """P rows: A (l) then B (t-l) as point lists. class(A u D, C u B)"""
    out=np.zeros((len(P1),len(P2)),np.int32)
    for i in prange(len(P1)):
        a=np.zeros(t,np.int64);b=np.zeros(t,np.int64)
        for j in range(len(P2)):
            for s in range(l): a[s]=P1[i,s];b[s]=P2[j,s]
            for s in range(l,t): a[s]=P2[j,s];b[s]=P1[i,s]
            isort(a,t);isort(b,t);I=rank_ms(a,t,BN);J=rank_ms(b,t,BN)
            out[i,j]=T3[repid[w[I]],can[I],can[J]]
    return out
def block(L,l,k,group=None,chars=None):
    """group: list of point permutations (subgroup preserving k); chars: matching +-1/complex values.
    returns list of (coef, index matrix) so that Block(y)=sum coef*y[idx]"""
    X,Y,o=monos(L,l,k);pts=np.concatenate([X.a[o[:,0],:l],Y.a[o[:,1],:L.t-l]],axis=1).astype(np.int64)
    if group is None: group=[np.arange(L.d)];chars=[1.]
    key={tuple(np.concatenate([np.sort(q[:l]),np.sort(q[l:])])):i for i,q in enumerate(pts.tolist()) for q in [np.array(q)]}
    n=len(pts)
    if n==0: return None
    im=np.array([[key[tuple(np.concatenate([np.sort(g[q[:l]]),np.sort(g[q[l:]])]))] for q in pts] for g in group])
    seen=np.zeros(n,bool);reps=[]
    for i in range(n):
        if not seen[i]:
            orb=im[:,i];seen[orb]=True
            if abs(sum(c for c,x in zip(chars,orb) if x==i))>1e-9: reps.append(i)
    reps=np.array(reps,int)
    if len(reps)==0: return None
    return [(c,entries(pts[reps],np.sort(g[pts[reps][:,:l]],1) if 0 else np.concatenate([g[pts[reps][:,:l]],g[pts[reps][:,l:]]],1),L.t,l,L.BN,L.M.w,L.repid,L.can,L.T3)) for g,c in zip(group,chars)]
def evalb(blk,y):
    M=sum(c*y[i] for c,i in blk);
    M=(M+M.conj().T)/2
    if np.iscomplexobj(M):
        return np.block([[M.real,-M.imag],[M.imag,M.real]])
    return M
def solve(pr,h,B,blocks,verbose=1,tol=1e-9,scale=True):
    """min pr.y, y=h+B u, blocks PSD. barrier Newton. returns lower bound"""
    m=B.shape[1];F0=[evalb(b,h) for b in blocks];F=[np.array([evalb(b,B[:,j]) for j in range(m)]) for b in blocks]
    # normalise by Haar block and drop numerically null directions
    R=[]
    for i in range(len(F0)):
        e,V=np.linalg.eigh(F0[i]);keep=e>1e-10*e.max();W=V[:,keep]/np.sqrt(e[keep]);R.append(W)
        F0[i]=np.eye(keep.sum());F[i]=np.einsum('ab,jac->jbc',W,F[i]@W,optimize=True)
    N=sum(len(f) for f in F0);c=pr@B;c0=pr@h
    if verbose: print('  sizes',[len(f) for f in F0],'vars',m,flush=True)
    u=np.zeros(m);tau=1./max(abs(c).max(),1e-9)
    mu=N
    tau=N/ (0.05*c0)
    def S(u): return [F0[i]+np.tensordot(u,F[i],1) for i in range(len(F0))]
    def barrier(u):
        v=0
        for s in S(u):
            try:C=np.linalg.cholesky(s)
            except np.linalg.LinAlgError:return np.inf
            v-=2*np.log(np.diag(C)).sum()
        return v
    for outer in range(60):
        for itn in range(40):
            g=tau*c.copy();H=np.zeros((m,m))
            for i,s in enumerate(S(u)):
                Ci=np.linalg.inv(np.linalg.cholesky(s));G=(Ci@F[i]@Ci.T).reshape(m,-1);n1=len(s)
                g-=G[:,::n1+1].sum(1);H+=G@G.T
            dx=np.linalg.lstsq(H,-g,rcond=1e-14)[0];dec2=-g@dx
            f0=tau*c@u+barrier(u);st=1.
            while True:
                f1=tau*c@(u+st*dx)+barrier(u+st*dx)
                if f1<=f0-.1*st*dec2+1e-9*abs(f0) and np.isfinite(f1):break
                st*=.5
                if st<1e-10:break
            u=u+st*dx
            if dec2<1e-6 or st<1e-10:break
        val=c0+c@u;gap=N/tau
        if gap<tol*abs(val) or (st<1e-10):break
        tau*=8
    return val,gap,h+B@u
def trans(L,char=(0,0)):
    p=L.p;G=[];C=[]
    for s,t in it.product(range(p),repeat=2):
        G.append(np.array([((x+s)%p)*p+(y+t)%p for x in range(p) for y in range(p)]));C.append(np.exp(2j*np.pi*(char[0]*s+char[1]*t)/p) if any(char) else 1.)
    return G,C
