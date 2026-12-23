import numpy as np, time, scipy.linalg as sl
from lmi import hess_block
class Barrier:
    """min c.y over y = h + B u  s.t. y[idx_b] PSD, a_k.y >= 0 (cuts), |u|^2 <= rho2"""
    def __init__(s,blocks,c,h,B,mult=1e3):
        s.blocks=blocks;s.c=c;s.h=h;s.B=B;s.cuts=np.zeros((0,len(h)));s.rho2=mult*(h@h);s.nc=len(h)
    def y(s,u): return s.h+s.B@u
    def bar(s,u):
        q=s.rho2-u@u
        if q<=0:return np.inf
        v=-np.log(q);y=s.y(u)
        if len(s.cuts):
            sl_=s.cuts@y
            if (sl_<=0).any():return np.inf
            v-=np.log(sl_).sum()
        for b in s.blocks:
            C,info=sl.lapack.dpotrf(y[b],lower=1)
            if info:return np.inf
            v-=2*np.log(np.diag(C)).sum()
        return v
    def nu(s): return sum(len(b) for b in s.blocks)+len(s.cuts)+1
    def center(s,u,tau,maxit=60,tol=1e-7):
        B=s.B;cu=B.T@s.c;m=B.shape[1]
        for it in range(maxit):
            y=s.y(u);H=np.zeros((s.nc,s.nc));g=np.zeros(s.nc)
            for b in s.blocks:
                Q=np.linalg.inv(y[b]);Q=(Q+Q.T)/2;hess_block(b,Q,s.nc,H,g)
            if len(s.cuts):
                sl_=s.cuts@y;A=s.cuts/sl_[:,None];g+=A.sum(0);H+=A.T@A
            q=s.rho2-u@u;gu=tau*cu-B.T@g+2*u/q;Hu=B.T@H@B+2*np.eye(m)/q+4*np.outer(u,u)/q**2
            sc=1/np.sqrt(np.diag(Hu));Hs=Hu*sc[:,None]*sc[None,:]
            try: dx=-sc*sl.cho_solve(sl.cho_factor(Hs),sc*gu)
            except np.linalg.LinAlgError:
                e,V=np.linalg.eigh(Hs);e=np.maximum(e,1e-14*e[-1]);dx=-sc*(V@((V.T@(sc*gu))/e))
            dec=-gu@dx;f0=tau*(cu@u)+s.bar(u);st=1.;ok=False
            while st>1e-9:
                f1=tau*(cu@(u+st*dx))+s.bar(u+st*dx)
                if np.isfinite(f1) and f1<=f0-.1*st*dec:ok=True;break
                st*=.5
            if not ok:break
            u=u+st*dx
            if dec<tol:break
        s.dec=dec;return u
    def lower(s,u,tau): return s.c@s.y(u)-(s.nu()-1)/tau
