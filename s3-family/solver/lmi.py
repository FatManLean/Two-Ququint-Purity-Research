import numpy as np, time, scipy.linalg as sl
from numba import njit, prange
@njit(parallel=True,cache=True)
def hess_block(idx,Q,nc,H,g):
    k=idx.shape[0]
    for i in range(k):
        for j in range(k): g[idx[i,j]]+=Q[j,i]
    # H[c,d] += sum Q[j,kk] Q[l,i] over idx[i,j]=c, idx[kk,l]=d ; parallel over i with private rows is unsafe -> accumulate per thread
    nt=8;Hp=np.zeros((nt,nc,nc))
    for tid in prange(nt):
        for i in range(tid,k,nt):
            for j in range(k):
                c=idx[i,j]
                for kk in range(k):
                    q=Q[j,kk]
                    for l in range(k):
                        Hp[tid,c,idx[kk,l]]+=q*Q[l,i]
    for tid in range(nt): H+=Hp[tid]
def solve(blocks,c,h,B,mult=1e3,tol=1e-8,log=print,u=None,gap0=1.,save=None):
    """min c.(h+Bu) s.t. blocks(h+Bu) PSD and |u|^2 <= rho2 (scaled), damped Newton barrier path"""
    nc=len(h);m=B.shape[1];Nd=sum(len(b) for b in blocks)+1
    rho2=mult*(h@h);u=np.zeros(m) if u is None else u;c0=c@h;cu=B.T@c
    def mats(y): return [y[b] for b in blocks]
    def bar(u):
        q=rho2-u@u
        if q<=0:return np.inf
        v=-np.log(q);y=h+B@u
        for M in mats(y):
            C,info=sl.lapack.dpotrf(M,lower=1)
            if info:return np.inf
            v-=2*np.log(np.diag(C)).sum()
        return v
    tau=Nd/(gap0*abs(c0));t0=time.time()
    while True:
        for it in range(80):
            y=h+B@u;H=np.zeros((nc,nc));g=np.zeros(nc)
            for b,M in zip(blocks,mats(y)):
                Q=np.linalg.inv(M);Q=(Q+Q.T)/2;hess_block(b,Q,nc,H,g)
            q=rho2-u@u;gu=tau*cu-B.T@g+2*u/q;Hu=B.T@H@B+2*np.eye(m)/q+4*np.outer(u,u)/q**2
            sc=1/np.sqrt(np.diag(Hu));Hs=Hu*sc[:,None]*sc[None,:]
            try: dx=-sc*sl.cho_solve(sl.cho_factor(Hs),sc*gu)
            except np.linalg.LinAlgError:
                e,V=np.linalg.eigh(Hs);e=np.maximum(e,1e-14*e[-1]);dx=-sc*(V@((V.T@(sc*gu))/e))
            dec=-gu@dx
            f0=tau*(cu@u)+bar(u);st=1.;ok=False
            while st>1e-8:
                f1=tau*(cu@(u+st*dx))+bar(u+st*dx)
                if np.isfinite(f1) and f1<=f0-.1*st*dec:ok=True;break
                st*=.5
            if not ok:break
            u=u+st*dx
            if dec<1e-6:break
        val=c0+cu@u;log('  tau %.2e  value %.12f  dec %.1e  its %d  %.0fs'%(tau,val,dec,it,time.time()-t0),flush=True)
        if save: np.save(save,u)
        if Nd/tau<tol*abs(val):break
        tau*=4
    return val,u
