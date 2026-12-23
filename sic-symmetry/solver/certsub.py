"""Build a symmetric sum-of-squares certificate P - lam N^4 = Reynolds(sum_b m^* G_b m) + residual on a monomial subspace."""
import sys, numpy as np, pickle, time, json, gzip
import scipy.linalg as sl
from msub import Sub, Z15
from symfind import find
from fractions import Fraction

def group_closure(gens,k):
    G={(tuple(range(k)),tuple([0]*k),0)};fr=list(G)
    gl=[(tuple(p),tuple(np.array(c)%15),cj) for (p,c,cj) in gens]
    while fr:
        nf=[]
        for (p1,c1,j1) in fr:
            for (p2,c2,j2) in gl:
                p=tuple(p2[p1[j]] for j in range(k));sg=-1 if j2 else 1
                c=tuple((c2[p1[j]]+sg*c1[j])%15 for j in range(k));e=(p,c,j1^j2)
                if e not in G: G.add(e);nf.append(e)
        fr=nf
    return sorted(G)

def dual_centre(S,lam,x0,log=print):
    cv=S.c-lam*S.n;x=x0.copy()
    def phi(x):
        v=cv@x
        for b in S.blocks:
            C,info=sl.lapack.dpotrf(np.tensordot(x[b['params']],b['F'],1),lower=1)
            if info: return np.inf
            v-=2*np.log(np.diag(C)).sum()
        return v
    assert np.isfinite(phi(x))
    for it in range(500):
        g=cv.copy();H=np.zeros((len(cv),len(cv)))
        for b in S.blocks:
            M=np.tensordot(x[b['params']],b['F'],1);Ci=np.linalg.inv(np.linalg.cholesky(M))
            G=np.matmul(np.matmul(Ci[None],b['F']),Ci.T[None]).reshape(len(b['params']),-1);kk=M.shape[0]
            idx=b['params'];g[idx]-=G[:,::kk+1].sum(1);H[np.ix_(idx,idx)]+=G@G.T
        dx=-np.linalg.lstsq(H,g,rcond=1e-14)[0];dec=-g@dx;f0=phi(x);st=1. if dec<.25 else 1/(1+np.sqrt(dec))
        while st>1e-14 and not (np.isfinite(phi(x+st*dx)) and phi(x+st*dx)<=f0+1e-13*abs(f0)): st*=.5
        x=x+st*dx
        if it%10==0: log('    centre it %d dec %.2e |g| %.2e'%(it,dec,np.linalg.norm(g)),flush=True)
        if abs(dec)<1e-18 or st<=1e-14: break
    log('    centre done: it %d dec %.2e |g| %.2e'%(it,dec,np.linalg.norm(g)),flush=True)
    return x

def build(name,coords,gens,lam,x0,log=print):
    S=Sub(coords,gens,log=log)
    x=dual_centre(S,lam,x0,log=log)
    blocks=[];mineig=np.inf
    for b in S.blocks:
        M=np.tensordot(x[b['params']],b['F'],1)
        if b['real']: Q=np.linalg.inv(M);Q=(Q+Q.T)/2;fac=1
        else:
            m=M.shape[0]//2;Mc=M[:m,:m]+1j*M[m:,:m];Q=np.linalg.inv(Mc);Q=(Q+Q.conj().T)/2;fac=2
        mineig=min(mineig,np.linalg.eigvalsh(Q)[0]/np.linalg.eigvalsh(Q)[-1])
        blocks.append(dict(rows=b['rows'],W=np.conj(b['V']),Q=fac*Q.T,G=fac*(b['V']@Q@b['V'].conj().T).T))
    log('    smallest Gram eigenvalue ratio %.3e'%mineig)
    return S,blocks

def expand(k,blocks,M4):
    """coefficients of sum_b m^* G m over monomial pairs (A,B) -> complex, as dense array indexed like Sub.pid"""
    mi={A:i for i,A in enumerate(M4)};nM=len(M4);out=np.zeros(nM*nM,complex)
    for b in blocks:
        rows=b['rows'];G=b['G'];nb=len(rows)
        holo=np.array([[mi[tuple(sorted(Bi+Aj))] for (Aj,Bj) in rows] for (Ai,Bi) in rows])
        anti=np.array([[mi[tuple(sorted(Ai+Bj))] for (Aj,Bj) in rows] for (Ai,Bi) in rows])
        # term G_ij conj(m_i) m_j = G_ij a^{B_i+A_j} abar^{A_i+B_j}
        np.add.at(out,(holo*nM+anti).ravel(),G.ravel())
    return out

def reynolds(coef,k,M4,group):
    mi={A:i for i,A in enumerate(M4)};nM=len(M4);acc=np.zeros_like(coef)
    Ah=[np.array(A) for A in M4]
    for (perm,chi,cj) in group:
        perm=np.array(perm);chi=np.array(chi);inv=np.argsort(perm)
        # (f o T)(a): T a has (T a)_{perm j} = z^chi_j T_cj(a_j).  monomial a^A abar^B o T
        #   = z^{chi(invA)-chi(invB)} a^{invA} abar^{invB}  (cj=0)  or  ... a^{invB} abar^{invA} (cj=1)
        img=np.array([mi[tuple(sorted(inv[A]))] for A in Ah]);ph=np.array([chi[inv[A]].sum() for A in Ah])
        ii,jj=np.meshgrid(np.arange(nM),np.arange(nM),indexing='ij')
        phase=Z15**((ph[ii]-ph[jj])%15)
        tgt=(img[jj]*nM+img[ii]) if cj else (img[ii]*nM+img[jj])
        np.add.at(acc,tgt.ravel(),(coef.reshape(nM,nM)*phase).ravel())
    return acc/len(group)
