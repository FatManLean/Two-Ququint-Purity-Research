"""Certificate from a primal central point: Q_b = M_b(x)^{-1}/tau, level and Gram corrected so that the
symmetrised identity holds to rounding error.   usage: python3 kktcert.py name tau"""
import sys, numpy as np, pickle, math
from msub import Sub, Z15
from certsub import expand, reynolds, group_closure
name=sys.argv[1];tau=float(sys.argv[2])
from spaces import class31, class16
from symfind import find
coords={'c31_0':lambda:class31(0),'c31_1':lambda:class31(1),'c16_0':lambda:class16(2,0),'c16_2':lambda:class16(2,2)}[name]()
syms=find(coords);rng=np.random.default_rng(0)
gens=[(p,c,cj) for (p,c,cj,info) in syms]
diag=[(p,c,cj) for (p,c,cj,info) in syms if info[0]=='grading']
rest=[g for g in gens if g not in diag]
pick=diag+[rest[i] for i in rng.choice(len(rest),size=min(8,len(rest)),replace=False)]
S=Sub(coords,pick)
x=np.load('x_%s.npy'%name)
Qs=[];AtQ=np.zeros(S.npar)
for b in S.blocks:
    M=np.tensordot(x[b['params']],b['F'],1);Q=np.linalg.inv(M)/tau;Q=(Q+Q.T)/2;Qs.append(Q)
    AtQ[b['params']]+=np.einsum('ij,pij->p',Q,b['F'])
# fit level: c - lam n ~ A^*(Q)
lam=float((S.c-AtQ)@S.n/(S.n@S.n));print('fitted level %.10f'%lam)
res=S.c-lam*S.n-AtQ;print('residual before correction %.3e (relative %.3e)'%(np.linalg.norm(res),np.linalg.norm(res)/np.linalg.norm(S.c)))
# min-norm correction in the span of the F's
AA=np.zeros((S.npar,S.npar))
for b in S.blocks:
    Fm=b['F'].reshape(len(b['params']),-1);AA[np.ix_(b['params'],b['params'])]+=Fm@Fm.T
z=np.linalg.lstsq(AA,res,rcond=1e-13)[0]
mineig=np.inf
for i,b in enumerate(S.blocks):
    Qs[i]=Qs[i]+np.tensordot(z[b['params']],b['F'],1)
    e=np.linalg.eigvalsh(Qs[i]);mineig=min(mineig,e[0]/e[-1])
AtQ=np.zeros(S.npar)
for Q,b in zip(Qs,S.blocks): AtQ[b['params']]+=np.einsum('ij,pij->p',Q,b['F'])
print('residual after correction %.3e   smallest Gram eigenvalue ratio %.3e'%(np.linalg.norm(S.c-lam*S.n-AtQ),mineig))
blocks=[]
for Q,b in zip(Qs,S.blocks):
    if b['real']: Qc=Q;fac=1
    else: m=Q.shape[0]//2;Qc=Q[:m,:m]+1j*Q[m:,:m];fac=2
    Qc=(Qc+Qc.conj().T)/2
    blocks.append(dict(rows=[(list(A),list(B)) for A,B in b['rows']],W=np.ascontiguousarray(np.conj(b['V'])),Q=fac*Qc.T))
G=group_closure(pick,len(coords))
# round the level down slightly so that it is a short rational
from fractions import Fraction
lamr=Fraction(lam)
pickle.dump(dict(name=name,coords=coords,group=[(list(map(int,p)),list(map(int,c)),int(cj)) for (p,c,cj) in G],lam=str(lamr),blocks=blocks),open('cert_%s.pkl'%name,'wb'))
print('wrote cert_%s.pkl with level %s = %.10f (1/13 = %.10f)'%(name,lamr,float(lamr),1/13))
