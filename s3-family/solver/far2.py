"""Degree-8 relaxation of min P on the far region (outside 1/21-caps around all 120 minimizers)
of the S3-fixed 7-dim subspace. Localizing constraints imposed through growing subspaces (ACCPM)."""
from loc import *
from lmi import hess_block
import scipy.linalg as sl, pickle, sys
Z3=perm(lambda q:mul(zeta,q));Fr=perm(frob);mu=next(a for a in pts if pw(a,12)==(1,0) and pw(a,4)!=(1,0) and pw(a,6)!=(1,0))
S=Space([Z3,Fr],[lambda q:mul(mu,q)]);R=Relax(S,4,log=lambda *a,**k:None);nc=R.nc
reps=np.load('reps7.npy');sq=np.sqrt(S.size)
CR=float(sys.argv[1]) if len(sys.argv)>1 else 0.99774
parts=[]
for v in reps:
    w1=v/sq;assert abs(np.sum(S.size*abs(w1)**2)-1)<1e-12
    parts+=loc_parts(S,R,w1,np.arccos(np.sqrt(CR)))
U_,s_,Vt=np.linalg.svd(R.n[None,:]);B=Vt[1:].T;h=R.h/(R.n@R.h);c=R.pr;cu=B.T@c;mB=B.shape[1]
def emb(H): return np.block([[H.real,-H.imag],[H.imag,H.real]])
class CutBlock:
    def __init__(s,part): s.part=part;s.k=len(part[0]);s.W=np.zeros((s.k,0),complex);s.T=np.zeros((nc+1,0,0),complex)
    def add(s,X):
        X=X-s.W@(s.W.conj().T@X);U,sv,_=np.linalg.svd(X,full_matrices=False);X=U[:,sv>1e-6]
        if X.shape[1]==0:return 0
        W=np.hstack([s.W,X]);w=W.shape[1];T=np.zeros((nc+1,w,w),complex)
        for g,idx in s.part[1]:
            fl=idx.ravel()
            for a in range(w):
                Z=(g*np.conj(W[:,a])[:,None]*W[None,:,:].transpose(0,1,2)[0]) if 0 else None
            # T[c][a,b] = sum_{ij: idx=c} g conj(W[i,a]) W[j,b]
            M=np.einsum('ia,jb->ijab',np.conj(W),W).reshape(s.k*s.k,w*w)*g
            np.add.at(T.reshape(nc+1,w*w),np.where(fl<0,nc,fl),M)
        s.W=W;s.T=T[:nc];return X.shape[1]
    def mat(s,y): return np.tensordot(y,s.T,1)
def bar(u,cuts,rho2):
    q=rho2-u@u
    if q<=0:return np.inf
    y=h+B@u;v=-np.log(q)
    for b in R.blocks:
        C,info=sl.lapack.dpotrf(y[b],lower=1)
        if info:return np.inf
        v-=2*np.log(np.diag(C)).sum()
    for cb in cuts:
        if cb.W.shape[1]==0:continue
        try:C=np.linalg.cholesky(cb.mat(y))
        except np.linalg.LinAlgError:return np.inf
        v-=2*np.log(abs(np.diag(C))).sum()
    return v
def center(u,tau,cuts,rho2,maxit=80,tol=1e-8):
    for it in range(maxit):
        y=h+B@u;H=np.zeros((nc,nc));g=np.zeros(nc)
        for b in R.blocks:
            Q=np.linalg.inv(y[b]);Q=(Q+Q.T)/2;hess_block(b,Q,nc,H,g)
        for cb in cuts:
            w=cb.W.shape[1]
            if w==0:continue
            Mc=cb.mat(y);C=np.linalg.cholesky(Mc);Ci=sl.solve_triangular(C,np.eye(w),lower=True)
            X=np.matmul(np.matmul(Ci,cb.T),Ci.conj().T).reshape(nc,w*w)    # C^-1 T_c C^-H
            g+=np.real(np.einsum('cii->c',X.reshape(nc,w,w)));H+=np.real(X@X.conj().T)
        q=rho2-u@u;gu=tau*cu-B.T@g+2*u/q;Hu=B.T@H@B+2*np.eye(mB)/q+4*np.outer(u,u)/q**2
        sc=1/np.sqrt(np.diag(Hu));Hs=Hu*sc[:,None]*sc[None,:]
        try: dx=-sc*sl.cho_solve(sl.cho_factor(Hs),sc*gu)
        except np.linalg.LinAlgError:
            e,V=np.linalg.eigh(Hs);e=np.maximum(e,1e-14*e[-1]);dx=-sc*(V@((V.T@(sc*gu))/e))
        dec=-gu@dx;f0=tau*(cu@u)+bar(u,cuts,rho2);st=1.;ok=False
        while st>1e-9:
            f1=tau*(cu@(u+st*dx))+bar(u+st*dx,cuts,rho2)
            if np.isfinite(f1) and f1<=f0-.1*st*dec:ok=True;break
            st*=.5
        if not ok:break
        u=u+st*dx
        if dec<tol:break
    return u,dec,it
if __name__=='__main__':
    rho2=1e3*(h@h);cuts=[CutBlock(p) for p in parts];u=np.zeros(mB);nu0=sum(len(b) for b in R.blocks)+1
    tau=nu0/(c@h);t0=time.time();best=-1;q=int(sys.argv[2]) if len(sys.argv)>2 else 6
    for rnd in range(300):
        u,dec,its=center(u,tau,cuts,rho2);y=h+B@u;nu=nu0+sum(cb.W.shape[1] for cb in cuts)
        lb=c@y-(nu-1)/tau if dec<1e-5 else float('nan')
        if lb==lb: best=max(best,lb)
        mins=[];added=0
        for cb in cuts:
            L=loc_eval(cb.part,y);e,V=np.linalg.eigh(L);sc=abs(e).max();mins.append(e[0]/sc)
            neg=np.flatnonzero(e<-1e-10*sc)[:q]
            if len(neg): added+=cb.add(V[:,neg])
        print('rnd %d tau %.2e value %.10f lower %.10f best %.10f (target 0.0784) dec %.0e/%d locmin %.1e added %d dims %s %.0fs'%(rnd,tau,c@y,lb,best,dec,its,min(mins),added,[cb.W.shape[1] for cb in cuts],time.time()-t0),flush=True)
        pickle.dump(dict(u=u,tau=tau,W=[cb.W for cb in cuts]),open('far2_state.pkl','wb'))
        if best>0.0784+1e-7 and added==0: print('DONE: relaxation value exceeds 49/625');break
        if added:
            th=0.
            while not np.isfinite(bar((1-th)*u,cuts,rho2)): th=th+0.02 if th<0.9 else 1-(1-th)/2
            u=(1-th)*u
            if th>0: tau/=2
        else:
            tau*=3
