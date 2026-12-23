from engine import *
from sdp import trans,basis
import time
@njit(parallel=True,cache=True)
def imap(G,A,B,l,m,BN,key,order,nB):
    """image index of each pair (A[i],B[i]) under each g; key sorted by order"""
    n=len(A);out=np.zeros((len(G),n),np.int32)
    for g in prange(len(G)):
        buf=np.zeros(max(l,m,1),np.int64)
        for i in range(n):
            for s in range(l): buf[s]=G[g,A[i,s]]
            isort(buf,l);ra=rank_ms(buf,l,BN)
            for s in range(m): buf[s]=G[g,B[i,s]]
            isort(buf,m);rb=rank_ms(buf,m,BN)
            c=ra*nB+rb;j=np.searchsorted(key,c)
            out[g,i]=order[j] if j<n and key[j]==c else -1
    return out
@njit(parallel=True,cache=True)
def ent(P,Q,t,l,BN,w,repid,can,T3,out):
    n=len(P)
    for i in prange(n):
        a=np.zeros(t,np.int64);b=np.zeros(t,np.int64)
        for j in range(len(Q)):
            for s in range(l): a[s]=P[i,s];b[s]=Q[j,s]
            for s in range(l,t): a[s]=Q[j,s];b[s]=P[i,s]
            isort(a,t);isort(b,t);I=rank_ms(a,t,BN);J=rank_ms(b,t,BN);out[i,j]=T3[repid[w[I]],can[I],can[J]]
def pairs(L,l,k):
    p=L.p;m=L.t-l;X=MS(p,l);Y=MS(p,m);W=np.array([dec(c,p) for c in range(p**5)]);
    byw=[np.flatnonzero(Y.w==c) for c in range(p**5)];tgt=((W[X.w]-np.array(k))%p)@(p**np.arange(4,-1,-1))
    ia=np.repeat(np.arange(X.n),[len(byw[c]) for c in tgt]);ib=np.concatenate([byw[c] for c in tgt]) if len(ia) else np.zeros(0,int)
    return X,Y,ia,ib.astype(np.int64)
class Block:
    """sector of the (l,t-l) block at weight difference k transforming by a character of G"""
    def __init__(s,L,l,k,G,chars,name=''):
        s.L=L;s.name=name;m=L.t-l;X,Y,ia,ib=pairs(L,l,k);n=len(ia);s.raw=n;s.idx=None;s.n=0
        if n==0:return
        G=np.array(G,np.int64);code=ia*Y.n+ib;order=np.argsort(code)
        A=X.a[ia][:,:l].astype(np.int64);B=Y.a[ib][:,:m].astype(np.int64) if m else np.zeros((n,1),np.int64)
        im=imap(G,A,B,l,m,L.BN,code[order],order,Y.n);assert im.min()>=0
        first=im.min(0)==np.arange(n);ch=np.array(chars);chi=(ch[:,None]*(im==np.arange(n)[None,:])).sum(0)
        R=np.flatnonzero(first&(abs(chi)>1e-9));s.n=len(R)
        if s.n==0:return
        P=np.concatenate([A[R],B[R][:,:m]],1);s.P=P;s.ch=ch;s.idx=np.zeros((len(G),s.n,s.n),np.int32)
        for g in range(len(G)): ent(P,G[g][P],L.t,l,L.BN,L.M.w,L.repid,L.can,L.T3,s.idx[g])
    def ev(s,y):
        if np.iscomplexobj(s.ch):
            M=sum(c*y[i] for c,i in zip(s.ch,s.idx));M=(M+M.conj().T)/2;return np.block([[M.real,-M.imag],[M.imag,M.real]])
        M=np.zeros((s.n,s.n));acc(M,s.idx,s.ch.astype(np.float64),y);return (M+M.T)/2
@njit(parallel=True,cache=True)
def acc(M,idx,ch,y):
    for i in prange(M.shape[0]):
        for g in range(len(ch)):
            for j in range(M.shape[1]): M[i,j]+=ch[g]*y[idx[g,i,j]]
def gl(p): return [(a,b,c,d) for a,b,c,d in it.product(range(p),repeat=4) if (a*d-b*c)%p]
def lin(M,p):
    a,b,c,d=M;return np.array([((x*a+y*c)%p)*p+(x*b+y*d)%p for x in range(p) for y in range(p)])
def stab(k,p):
    X,Y,Z=k[2:];o=[]
    for a,b,c,d in gl(p):
        if ((a*a*X+c*c*Y+2*a*c*Z-X)%p,(b*b*X+d*d*Y+2*b*d*Z-Y)%p,(a*b*X+c*d*Y+(a*d+b*c)*Z-Z)%p)==(0,0,0): o.append((a,b,c,d))
    return o
def KS(p): return {'0':(0,0,0,0,0),'r1a':(0,0,1,0,0),'r1b':(0,0,2,0,0),'r2a':(0,0,1,1,0),'r2b':(0,0,1,2,0)}
class Ipm:
    def __init__(s,c0,c): s.c0=c0;s.c=c;s.Fs=[]
    def solve(s,tol=1e-8,u=None,log=None,start=.03,fac=5.):
        import scipy.linalg as sl
        Fs=s.Fs;c=s.c;m=len(c);N=sum(f.shape[1] for f in Fs);tau=N/(start*s.c0);u=np.zeros(m) if u is None else u
        X=lambda u:[np.eye(f.shape[1])+np.tensordot(u,f,1) for f in Fs]
        def bar(u):
            v=0
            for z in X(u):
                try:C=np.linalg.cholesky(z)
                except np.linalg.LinAlgError:return np.inf
                v-=2*np.log(np.diag(C)).sum()
            return v
        ok=True
        while True:
            for itn in range(100):
                g=tau*c.copy();H=np.zeros((m,m))
                for f,z in zip(Fs,X(u)):
                    Ci=np.linalg.inv(np.linalg.cholesky(z));G=np.matmul(np.matmul(Ci,f),Ci.T).reshape(m,-1);g-=G[:,::f.shape[1]+1].sum(1);H+=G@G.T
                sc=1/np.sqrt(np.diag(H)+1e-300);Hs=H*sc[:,None]*sc[None,:]
                try: dx=-sc*sl.cho_solve(sl.cho_factor(Hs+1e-15*np.eye(m)),sc*g)
                except Exception: dx=-sc*np.linalg.lstsq(Hs,sc*g,rcond=1e-15)[0]
                dec=-g@dx;st=1. if dec<.25 else 1/(1+np.sqrt(dec));
                b0=bar(u);f0=tau*(c@u)+b0
                # damped Newton with growth
                best=None
                for q in (1.,.5,.25,.1,.03,.01,.001):
                    if q<st*.5 and best is not None:break
                    v=tau*(c@(u+q*dx))+bar(u+q*dx)
                    if np.isfinite(v) and v<f0+1e-9*abs(f0): best=q;break
                if best is None: break
                u=u+best*dx
                if dec<1e-3:break
            s.dec=dec
            if log: log('   tau %.1e val %.9f dec %.1e it %d'%(tau,s.c0+c@u,dec,itn),flush=True)
            if dec>1: ok=False;break
            if N/tau<tol*s.c0:break
            tau*=fac
        s.u=u;s.tau=tau;s.ok=ok
        return s.c0+c@u,N/tau,ok
def norm_block(b,h,B,W=None):
    """returns whitening N with N^T b(h) N = I and tensor of N^T b(B_j) N (optionally compressed by W)"""
    H=b.ev(h);e,V=np.linalg.eigh(H);keep=e>1e-10*e.max();N=V[:,keep]/np.sqrt(e[keep]);return N
def tens(b,B,A):
    F=np.zeros((B.shape[1],A.shape[1],A.shape[1]))
    for j in range(B.shape[1]):
        M=A.T@(b.ev(B[:,j])@A);F[j]=(M+M.T)/2
    return F
