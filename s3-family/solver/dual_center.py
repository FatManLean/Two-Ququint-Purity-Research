"""Dual analytic centre at a target level lam_t: minimise (c - lam_t n).y - sum log det M_b(y) - sum log det W^*Loc(y)W
over all y (no normalisation). At the minimiser, Q_b = M_b(y)^-1, Z_k = (W^*Loc W)^-1 satisfy
c - lam_t n = sum A_b^*(Q_b) + sum a_k(Z_k) + grad, grad -> 0."""
import sys
sys.argv=[sys.argv[0],'0.99774','6']+sys.argv[1:]
exec(open('far2.py').read().split("if __name__=='__main__':")[0])
from fractions import Fraction
lam_t=float(Fraction(sys.argv[3])) if len(sys.argv)>3 else 0.078401
st=pickle.load(open(sys.argv[4] if len(sys.argv)>4 else 'far2_best.pkl','rb'))
cuts=[CutBlock(p) for p in parts]
for cb,W in zip(cuts,st['W']):
    if W.shape[1]: cb.add(W)
cuts=[cb for cb in cuts if cb.W.shape[1]]
cvec=c-lam_t*R.n
def phi(y):
    v=cvec@y
    for b in R.blocks:
        C,info=sl.lapack.dpotrf(y[b],lower=1)
        if info:return np.inf
        v-=2*np.log(np.diag(C)).sum()
    for cb in cuts:
        try:C=np.linalg.cholesky(cb.mat(y))
        except np.linalg.LinAlgError:return np.inf
        v-=2*np.log(abs(np.diag(C))).sum()
    return v
def grad_hess(y,hess=True):
    H=np.zeros((nc,nc)) if hess else None;g=np.zeros(nc)
    for b in R.blocks:
        Q=np.linalg.inv(y[b]);Q=(Q+Q.T)/2
        if hess: hess_block(b,Q,nc,H,g)
        else: np.add.at(g,b.ravel(),Q.ravel())
    for cb in cuts:
        w=cb.W.shape[1];Mc=cb.mat(y);C=np.linalg.cholesky(Mc);Ci=sl.solve_triangular(C,np.eye(w),lower=True)
        X=np.matmul(np.matmul(Ci,cb.T),Ci.conj().T).reshape(nc,w*w)
        g+=np.real(np.einsum('cii->c',X.reshape(nc,w,w)))
        if hess: H+=np.real(X@X.conj().T)
    return cvec-g,H
y0=h+B@st['u']
ss=np.exp(np.linspace(-5,25,301));vals=[phi(s*y0) for s in ss];s0=ss[int(np.argmin(vals))];y=s0*y0
small=0;print('start scale %.3e phi %.6e'%(s0,phi(y)),flush=True);t0=time.time()
for it in range(200):
    gr,H=grad_hess(y);d=np.sqrt(np.diag(H));Hs=H/d[:,None]/d[None,:]
    try: dy=-sl.cho_solve(sl.cho_factor(Hs),gr/d)/d
    except np.linalg.LinAlgError:
        e,V=np.linalg.eigh(Hs);e=np.maximum(e,1e-15*e[-1]);dy=-(V@((V.T@(gr/d))/e))/d
    dec=-gr@dy;f0=phi(y);st_=1. if dec<0.5 else 1/(1+np.sqrt(dec))
    while not np.isfinite(phi(y+st_*dy)) or phi(y+st_*dy)>f0+1e-12*abs(f0): 
        st_*=.5
        if st_<1e-12:break
    y=y+st_*dy;gr2,_=grad_hess(y,False)
    print('it %d dec %.3e step %.2e |grad| %.3e rel %.3e  %.0fs'%(it,dec,st_,np.linalg.norm(gr2),np.linalg.norm(gr2)/np.linalg.norm(cvec),time.time()-t0),flush=True)
    np.savez('dual_center.npz',y=y,lam_t=lam_t)
    small=small+1 if dec<1e-16 else 0
    if small>=6:break
np.savez('dual_center.npz',y=y,lam_t=lam_t)
pickle.dump([cb.W for cb in cuts],open('dual_W.pkl','wb'))
