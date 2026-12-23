"""Clifford-averaged moment engine for two qudits of prime dimension p at level t (bidegree (t,t))."""
import numpy as np, itertools as it, sys, time
from numba import njit, prange
from math import comb, factorial
from functools import lru_cache

@njit(cache=True)
def rank_ms(a,m,BN):          # a sorted nondecreasing, combinatorial rank
    r=0
    for s in range(m): r+=BN[a[s]+s,s+1]
    return r
@njit(cache=True)
def isort(a,m):
    for i in range(1,m):
        v=a[i];j=i-1
        while j>=0 and a[j]>v: a[j+1]=a[j];j-=1
        a[j+1]=v
@njit(cache=True)
def allms(d,m,BN,n):
    out=np.zeros((n,max(m,1)),np.int8);a=np.zeros(m+1,np.int64)
    for c in range(n):
        out[rank_ms(a,m,BN),:m]=a[:m].astype(np.int8)
        j=0                      # next multiset (colex)
        while j<m-1 and a[j]==a[j+1]: j+=1
        a[j]+=1
        for i in range(j): a[i]=0
    return out
class MS:
    def __init__(s,p,m):
        s.p=p;d=p*p;s.m=m
        s.BN=np.array([[comb(i,j) for j in range(14)] for i in range(d+14)],np.int64)
        s.n=comb(d+m-1,m);s.a=allms(d,m,s.BN,s.n)
        s.w=weights(s.a,m,p)
@njit(cache=True)
def weights(A,m,p):
    n=len(A);w=np.zeros(n,np.int64)
    for i in range(n):
        s=np.zeros(5,np.int64)
        for j in range(m):
            a=A[i,j]//p;b=A[i,j]%p
            s[0]+=a;s[1]+=b;s[2]+=a*a;s[3]+=b*b;s[4]+=a*b
        c=0
        for j in range(5): c=c*p+s[j]%p
        w[i]=c
    return w
def dec(c,p):
    r=[]
    for _ in range(5): r.append(c%p);c//=p
    return r[::-1]
def enc(v,p):
    c=0
    for x in v:c=c*p+x%p
    return c
def agl(p):
    G=[]
    for a,b,c,d in it.product(range(p),repeat=4):
        if (a*d-b*c)%p:
            for s,t in it.product(range(p),repeat=2):
                G.append([((x*a+y*c+s)%p)*p+(x*b+y*d+t)%p for x in range(p) for y in range(p)])
    return np.array(G,np.int64)
@njit(cache=True)
def actrank(g,a,m,BN,buf):
    for j in range(m): buf[j]=g[a[j]]
    isort(buf,m);return rank_ms(buf,m,BN)
@njit(cache=True)
def find(P,x):
    while P[x]!=x: P[x]=P[P[x]];x=P[x]
    return x
@njit(cache=True)
def pair_orbits(perms,n):
    P=np.arange(n*n)
    for i in range(n):
        for j in range(n):
            a=find(P,i*n+j);b=find(P,j*n+i)
            if a!=b: P[max(a,b)]=min(a,b)
    for g in range(len(perms)):
        for i in range(n):
            for j in range(n):
                a=find(P,i*n+j);b=find(P,perms[g,i]*n+perms[g,j])
                if a!=b: P[max(a,b)]=min(a,b)
    for x in range(n*n): P[x]=find(P,x)
    return P
class Level:
    def __init__(s,p,t,seed=0):
        s.p=p;s.t=t;s.d=p*p;M=s.M=MS(p,t);s.BN=M.BN;G=s.G=agl(p);rng=np.random.default_rng(seed)
        # weight action of AGL for multisets of size t: use formulas
        W=np.array([dec(c,p) for c in range(p**5)],np.int64)
        s.W=W
        def actw(g):
            o=g[0];s1,t1=o//p,o%p;e1=g[p];e2=g[1]
            a=(e1//p-s1)%p;b=(e1%p-t1)%p;c=(e2//p-s1)%p;d=(e2%p-t1)%p
            # (x,y)->(a x+c y+s1, b x+d y+t1)
            X,Y,XX,YY,XY=W.T
            nX=a*X+c*Y+t*s1;nY=b*X+d*Y+t*t1
            nXX=a*a*XX+c*c*YY+2*a*c*XY+2*s1*(a*X+c*Y)+t*s1*s1
            nYY=b*b*XX+d*d*YY+2*b*d*XY+2*t1*(b*X+d*Y)+t*t1*t1
            nXY=a*b*XX+c*d*YY+(a*d+b*c)*XY+s1*(b*X+d*Y)+t1*(a*X+c*Y)+t*s1*t1
            r=0
            for v in(nX,nY,nXX,nYY,nXY): r=r*p+v%p
            return r
        AW=np.array([actw(g) for g in G]);
        # sanity of the formula
        i=rng.integers(M.n,size=50);gi=rng.integers(len(G),size=50)
        for a,b in zip(i,gi):
            x=np.sort(G[b][M.a[a,:t]]);assert AW[b][M.w[a]]==weights(x[None,:].astype(np.int8),t,p)[0]
        order=np.argsort(M.w,kind='stable');start=np.searchsorted(M.w[order],np.arange(p**5+1))
        rep=AW.min(0);reps=np.unique(rep);s.reps=reps
        s.can=np.zeros(M.n,np.int32);s.repid=np.searchsorted(reps,rep).astype(np.int32)
        s.lists=[order[start[k]:start[k+1]] for k in reps]
        pos=np.full(M.n,-1,np.int64)
        for l in s.lists: pos[l]=np.arange(len(l))
        gto=np.array([np.flatnonzero(AW[:,k]==rep[k])[0] for k in range(p**5)])
        canon(M.a,t,M.w,G,gto,s.BN,pos,s.can)
        s.tab=[];off=0;s.cre=[]
        for k,l in zip(reps,s.lists):
            n=len(l);stab=np.flatnonzero(AW[:,k]==k)
            if n==0: s.tab.append(np.zeros((0,0),np.int64));continue
            ch=stab if len(stab)<=24 else rng.choice(stab,24,replace=False)
            perms=np.array([[pos[actrank(G[g],M.a[i],t,s.BN,np.zeros(t,np.int64))] for i in l] for g in ch])
            P=pair_orbits(perms,n);u,inv=np.unique(P,return_inverse=True)
            s.tab.append(inv.reshape(n,n)+off)
            for x in u: s.cre.append((l[x//n],l[x%n]))
            off+=len(u)
        s.nc=off;s.cre=np.array(s.cre)
        mx=max(len(l) for l in s.lists);s.T3=np.zeros((len(reps),mx,mx),np.int32)
        for i,x in enumerate(s.tab): s.T3[i,:len(x),:len(x)]=x
    def cls(s,I,J):  # arrays of ranks with equal weights
        k=s.repid[s.M.w[I]];return s.T3[k,s.can[I],s.can[J]]
@njit(cache=True)
def canon(A,t,w,G,gto,BN,pos,can):
    buf=np.zeros(t,np.int64)
    for i in range(len(A)): can[i]=pos[actrank(G[gto[w[i]]],A[i],t,BN,buf)]

def rows(L):
    """n: N^t,  pr: P N^(t-4)"""
    p,t,M=L.p,L.t,L.M
    f=[factorial(i) for i in range(16)]
    def mult(a,m):
        r=f[m];c=1
        for j in range(1,m):
            if a[j]==a[j-1]: c+=1;r//=c
            else: c=1
        return r
    n=np.zeros(L.nc)
    mu=np.array([mult(M.a[i],t) for i in range(M.n)],float)
    np.add.at(n,L.cls(np.arange(M.n),np.arange(M.n)),mu)
    pr=np.zeros(L.nc)
    if t==4: E=np.zeros((1,0),np.int64);em=np.ones(1)
    else:
        X=MS(p,t-4);E=X.a.astype(np.int64);em=np.array([mult(X.a[i],t-4) for i in range(X.n)],float)
    prow(p,t,E,em,L.BN,M.w,L.repid,L.can,L.T3,pr)
    return n,pr
@njit(cache=True)
def prow(p,t,E,em,BN,w,repid,can,T3,out):
    d=p*p;a=np.zeros(t,np.int64);b=np.zeros(t,np.int64)
    def ad(x,y): return ((x//p+y//p)%p)*p+(x%p+y%p)%p
    # by translation invariance fix x=0 and multiply by d
    for u in range(d):
        for v in range(d):
            for y in range(d):
                uv=ad(u,v)
                for e in range(len(E)):
                    a[0]=0;a[1]=uv;a[2]=ad(y,u);a[3]=ad(y,v)
                    b[0]=u;b[1]=v;b[2]=y;b[3]=ad(y,uv)
                    for j in range(t-4): a[4+j]=E[e,j];b[4+j]=E[e,j]
                    isort(a,t);isort(b,t);I=rank_ms(a,t,BN);J=rank_ms(b,t,BN)
                    out[T3[repid[w[I]],can[I],can[J]]]+=d*em[e]
@njit(cache=True)
def expand(a,t,p,BN,om):
    """expand prod over points (x,y) of p^-1/2 sum_c om^(y c) z_(x,c); returns ranks, coefs"""
    ranks=np.zeros(1,np.int64);
    cur=np.zeros((1,t),np.int64);co=np.ones(1,np.complex128);ln=0
    i=0
    while i<t:
        x=a[i]//p;j=i
        while j<t and a[j]//p==x: j+=1
        m=j-i                                     # block with first coordinate x
        # dense expansion over exponent vectors through ordered tuples -> multisets
        nm=BN[p+m-1,m];ce=np.zeros(nm,np.complex128);tup=np.zeros(m,np.int64);buf=np.zeros(m,np.int64)
        mem=np.zeros((nm,m),np.int64)
        tot=p**m
        for q in range(tot):
            r=q;ph=0
            for s in range(m): tup[s]=r%p;r//=p;ph+=tup[s]*(a[i+s]%p)
            for s in range(m): buf[s]=tup[s]
            isort(buf,m);rk=rank_ms(buf,m,BN);ce[rk]+=om[ph%p]
            for s in range(m): mem[rk,s]=x*p+buf[s]
        n0=len(co);nc=np.zeros((n0*nm,t),np.int64);nco=np.zeros(n0*nm,np.complex128)
        for u in range(n0):
            for v in range(nm):
                for s in range(ln): nc[u*nm+v,s]=cur[u,s]
                for s in range(m): nc[u*nm+v,ln+s]=mem[v,s]
                nco[u*nm+v]=co[u]*ce[v]
        cur=nc;co=nco;ln+=m;i=j
    out=np.zeros(len(co),np.int64)
    for u in range(len(co)): out[u]=rank_ms(cur[u],t,BN)
    return out,co
@njit(parallel=True,cache=True)
def tmat(cre,A,t,p,BN,w,repid,can,T3,maps,om,nc):
    T=np.zeros((len(cre),nc))
    for c in prange(len(cre)):
        bi=np.zeros(t,np.int64);bj=np.zeros(t,np.int64)
        for g in range(len(maps)):
            for s in range(t): bi[s]=maps[g,A[cre[c,0],s]];bj[s]=maps[g,A[cre[c,1],s]]
            isort(bi,t);isort(bj,t)
            I,ci=expand(bi,t,p,BN,om);J,cj=expand(bj,t,p,BN,om)
            wi=w[I];wj=w[J];oi=np.argsort(wi);oj=np.argsort(wj)
            u=0;v=0
            while u<len(oi) and v<len(oj):
                a=wi[oi[u]];b=wj[oj[v]]
                if a<b: u+=1
                elif b<a: v+=1
                else:
                    u2=u
                    while u2<len(oi) and wi[oi[u2]]==a: u2+=1
                    v2=v
                    while v2<len(oj) and wj[oj[v2]]==a: v2+=1
                    k=repid[a]
                    for x in range(u,u2):
                        X=I[oi[x]];cx=ci[oi[x]]
                        for y in range(v,v2):
                            Y=J[oj[y]];cy=cj[oj[y]]
                            T[c,T3[k,can[X],can[Y]]]+=cx.real*cy.real+cx.imag*cy.imag
                    u=u2;v=v2
    return T/(len(maps)*float(p)**t)
def fourier(L):
    p=L.p
    # representatives of GL2 / (subgroup preserving the second axis): images of lines
    maps=[]
    for M in [((0,1),(1,0))]+[((1,0),(k,1)) for k in range(p)]:
        (a,b),(c,d)=M
        # want distinct inverse images of the second line
        maps.append([((x*a+y*c)%p)*p+(x*b+y*d)%p for x in range(p) for y in range(p)])
    return tmat(L.cre,L.M.a,L.t,p,L.BN,L.M.w,L.repid,L.can,L.T3,np.array(maps,np.int64),np.exp(2j*np.pi*np.arange(p)/p),L.nc)
def projector(T,p):
    k=p*(p+1);a=(p-1)/k;b=-(p+1)/k;I=np.eye(len(T))
    return (T-a*I)@(T-b*I)/((1-a)*(1-b))
def By(L,z):
    """B-averaged moments of z, brute force over all equal-weight pairs"""
    A=L.M.a.astype(int);m=np.prod(z[A[:,:L.t]],axis=1);y=np.zeros(L.nc);cnt=np.zeros(L.nc)
    order=np.argsort(L.M.w,kind='stable');st=np.searchsorted(L.M.w[order],np.arange(L.p**5+1))
    for k in range(L.p**5):
        l=order[st[k]:st[k+1]]
        if len(l):
            c=L.T3[L.repid[k]][np.ix_(L.can[l],L.can[l])];v=np.real(np.outer(m[l],m[l].conj()))
            y+=np.bincount(c.ravel(),v.ravel(),L.nc);cnt+=np.bincount(c.ravel(),minlength=L.nc)
    return y/cnt
def purity(z,p):
    Z=z.reshape(p,p);s=0
    for a in range(p):
        for b in range(p): s+=(abs(np.fft.fft2(Z.conj()*np.roll(Z,(-a,-b),(0,1))))**4).sum()
    return s/p**2
if __name__=='__main__':
    p,t=int(sys.argv[1]),int(sys.argv[2]);t0=time.time();L=Level(p,t);print('classes',L.nc,'weight orbits',len(L.reps),time.time()-t0,flush=True)
    n,pr=rows(L);print('rows',time.time()-t0,flush=True)
    rng=np.random.default_rng(3);z=rng.normal(size=p*p)+1j*rng.normal(size=p*p);z/=np.linalg.norm(z)
    y=By(L,z);print('n.y',n@y,'p.y',pr@y,'P',purity(z,p))
    T=fourier(L);print('T',time.time()-t0,flush=True)
    E=projector(T,p);print('trace E',np.trace(E),'|E^2-E|',abs(E@E-E).max(),'|nE-n|',abs(n@E-n).max()/abs(n).max(),'|pE-p|',abs(pr@E-pr).max()/abs(pr).max(),flush=True)
    np.savez(f'lev_{p}_{t}.npz',E=E,n=n,pr=pr)
