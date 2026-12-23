"""Exact check of the degree-2t sum-of-squares barrier for two ququints.
Usage: python3 verify_barrier.py certificate_degree12.npz 6
Certificate: integers Y on the classes of balanced monomial pairs (engine.Level). The functional
L(z_I conj z_J) = Y[class(I,J)] for balanced (I,J), 0 otherwise, is checked to satisfy
  (a) invariance under AGL(2,5) generators and under (I,J)->(J,I),
  (b) every moment matrix of bidegree (l,t-l) is positive definite (one sector per orbit, exact
      floating-point Cholesky with a rigorous rounding bound),
and the exact rational value L(P N^(t-4)) / L(N^t) is printed."""
import sys, time, math
from fractions import Fraction
import numpy as np
from numba import njit, prange
from engine import Level, MS, rank_ms, isort, purity
from sectors import sector_orbits, Sector, gens

@njit(parallel=True)
def image_ranks(A,t,BN,g,out):
    for i in prange(len(A)):
        b=np.zeros(t,np.int64)
        for s in range(t): b[s]=g[A[i,s]]
        isort(b,t);out[i]=rank_ms(b,t,BN)
@njit(parallel=True)
def check_pairs(order,start,w,repid,can,T3,img,bad):
    for q in prange(len(start)-1):
        a0=start[q];a1=start[q+1]
        if a1==a0: continue
        k=repid[w[order[a0]]];kg=repid[w[img[order[a0]]]]
        for x in range(a0,a1):
            i=order[x];gi=img[i]
            if repid[w[gi]]!=kg: bad[q]+=1
            for y in range(a0,a1):
                j=order[y];c=T3[k,can[i],can[j]]
                if T3[k,can[j],can[i]]!=c: bad[q]+=1
                if T3[kg,can[gi],can[img[j]]]!=c: bad[q]+=1
@njit(parallel=True)
def objective_row(p,t,BN,w,repid,can,T3,E,em,nc,out):
    """coefficient sums of P N^(t-4), P = sum_{u,v} |sum_x z_x z_{x+u+v} conj(z_{x+u} z_{x+v})|^2"""
    d=p*p;acc=np.zeros((d,nc),np.int64)
    for x in prange(d):
        a=np.zeros(t,np.int64);b=np.zeros(t,np.int64)
        def ad(i,j): return ((i//p+j//p)%p)*p+(i%p+j%p)%p
        for u in range(d):
            for v in range(d):
                for y in range(d):
                    for e in range(len(E)):
                        a[0]=x;a[1]=ad(x,ad(u,v));a[2]=ad(y,u);a[3]=ad(y,v)
                        b[0]=ad(x,u);b[1]=ad(x,v);b[2]=y;b[3]=ad(y,ad(u,v))
                        for s in range(t-4): a[4+s]=E[e,s];b[4+s]=E[e,s]
                        isort(a,t);isort(b,t);I=rank_ms(a,t,BN);J=rank_ms(b,t,BN)
                        acc[x,T3[repid[w[I]],can[I],can[J]]]+=em[e]
    for x in range(d): out+=acc[x]
@njit(parallel=True)
def chol(A):
    n=len(A)
    for j in range(n):
        s=A[j,j]
        for k in range(j): s-=A[j,k]*A[j,k]
        if not s>0: return j
        r=np.sqrt(s);A[j,j]=r
        for i in prange(j+1,n):
            s=A[i,j]
            for k in range(j): s-=A[i,k]*A[j,k]
            A[i,j]=s/r
    return n
def certify_pd(M):
    """True only if M (exact doubles, symmetric) is positive definite, by Higham Thm 10.3."""
    n=len(M);u=2.0**-53;d=np.diag(M).copy()
    if not (d>0).all(): return False,'nonpositive diagonal'
    sc=2.0**(-np.round(np.log2(d)/2));A=M*sc[:,None]*sc[None,:]      # exact power-of-two scaling
    g=(n+1)*u/(1-(n+1)*u);mu=8*g*n;A[np.arange(n),np.arange(n)]-=mu
    j=chol(A)
    if j<n: return False,'Cholesky stopped at %d'%j
    R2=math.fsum((np.tril(A)**2).ravel().tolist())*(1+1e-6)
    err=u*float(np.abs(np.diag(M)*sc*sc-mu).max())+g*R2
    return mu>err,'mu %.3e  rounding bound %.3e'%(mu,err)
def main(cert,t):
    p=5;t0=time.time();C=np.load(cert,allow_pickle=True);Y=C['Y'].astype(np.int64);assert np.abs(Y).max()<2**52
    L=Level(p,t);assert L.nc==len(Y),(L.nc,len(Y))
    # the class numbering must match the certificate's representatives
    for (I,J),c in zip(C['reps'],range(len(Y))):
        I=np.sort(np.array(I));J=np.sort(np.array(J));a=rank_ms(I,t,L.BN);b=rank_ms(J,t,L.BN);assert L.T3[L.repid[L.M.w[a]],L.can[a],L.can[b]]==c
    print('classes',L.nc,'match certificate %.0fs'%(time.time()-t0),flush=True)
    # (a) invariance
    A=L.M.a[:,:t].astype(np.int64);order=np.argsort(L.M.w,kind='stable');start=np.searchsorted(L.M.w[order],np.arange(p**5+1))
    for g in gens(p):
        img=np.zeros(len(A),np.int64);image_ranks(A,t,L.BN,g,img);bad=np.zeros(p**5,np.int64);check_pairs(order,start,L.M.w,L.repid,L.can,L.T3,img,bad)
        assert bad.sum()==0,bad.sum()
    print('class map invariant under AGL(2,5) generators and swap %.0fs'%(time.time()-t0),flush=True)
    # normalisation and objective, exact integers
    f=math.factorial;nrow=np.zeros(L.nc,np.int64)
    for i in range(len(A)):
        m=np.bincount(A[i],minlength=p*p);nrow[L.T3[L.repid[L.M.w[i]],L.can[i],L.can[i]]]+=f(t)//math.prod(f(x) for x in m)
    X=MS(p,t-4);E=X.a[:,:t-4].astype(np.int64) if t>4 else np.zeros((1,0),np.int64)
    em=np.array([f(t-4)//math.prod(f(x) for x in np.bincount(E[e],minlength=p*p)) for e in range(len(E))],np.int64)
    prow=np.zeros(L.nc,np.int64);objective_row(p,t,L.BN,L.M.w,L.repid,L.can,L.T3,E,em,L.nc,prow)
    s=sum(int(a)*int(b) for a,b in zip(nrow,Y));v=sum(int(a)*int(b) for a,b in zip(prow,Y))
    assert s>0;val=Fraction(v,s)
    print('L(N^t) > 0;  L(P N^(t-4)) / L(N^t) =',float(val),' (1/13 = %.10f)  %.0fs'%(1/13,time.time()-t0),flush=True)
    # sanity: the objective row is the stabiliser purity (Weyl definition) on random states
    from engine import By
    rng=np.random.default_rng(1)
    for _ in range(3):
        z=rng.normal(size=p*p)+1j*rng.normal(size=p*p);z/=np.linalg.norm(z);m=By(L,z);P0=purity(z,p)
        print('  random state: purity %.15f   row on its averaged moments %.15f   N row %.15f'%(P0,prow@m,nrow@m));assert abs(prow@m-P0)<1e-12 and abs(nrow@m-1)<1e-12
    # (b) positivity of every sector block, l = ceil(t/2)..t; l < t/2 are the same matrices by swap symmetry
    ok=True;Yf=Y.astype(np.float64);nb=0
    for l in range((t+1)//2,t+1):
        Xs,Ys,As,Bs,WA,WB,K,orb=sector_orbits(p,t,l)
        for r in sorted(orb):
            S=Sector(L,l,r,Xs,Ys,As,Bs,K);res,msg=certify_pd(Yf[S.idx]);nb+=1;ok&=res
            print('  l=%d sector %4d  orbit size %4d  size %5d  positive definite: %s  (%s)  %.0fs'%(l,r,len(orb[r]),S.n,res,msg,time.time()-t0),flush=True)
    print('ALL BLOCKS POSITIVE DEFINITE' if ok else 'FAILED')
    if ok: print('Hence no identity  P N^%d - c N^%d = sum of squares of real forms  exists for c > %.12f (exact value %s)'%(t-4,t,float(val),val))
if __name__=='__main__': main(sys.argv[1],int(sys.argv[2]))
