"""Certificate by the dual analytic centre at a fixed level, started from a saved primal point."""
import sys, numpy as np, pickle
from fractions import Fraction
from msub import Sub
from certsub import dual_centre, group_closure
from spaces import class31, class16
from symfind import find
name=sys.argv[1];lam=Fraction(sys.argv[2])
coords={'c31_0':lambda:class31(0),'c31_1':lambda:class31(1)}[name]()
syms=find(coords);rng=np.random.default_rng(0)
gens=[(p,c,cj) for (p,c,cj,info) in syms]
diag=[(p,c,cj) for (p,c,cj,info) in syms if info[0]=='grading']
rest=[g for g in gens if g not in diag]
pick=diag+[rest[i] for i in rng.choice(len(rest),size=min(8,len(rest)),replace=False)]
S=Sub(coords,pick)
xc=np.load('x_%s.npy'%name);D=sum(b['F'].shape[1] for b in S.blocks);a=(S.c-float(lam)*S.n)@xc
print('start scale',D/a,flush=True)
x=dual_centre(S,float(lam),xc*D/a)
# Gram matrices in the solver's (real-embedded) form, then a min-norm correction of the remaining residual
Qs=[];AtQ=np.zeros(S.npar)
for b in S.blocks:
    M=np.tensordot(x[b['params']],b['F'],1);Q=np.linalg.inv(M);Q=(Q+Q.T)/2;Qs.append(Q);AtQ[b['params']]+=np.einsum('ij,pij->p',Q,b['F'])
res=S.c-float(lam)*S.n-AtQ;print('residual before correction %.3e'%np.linalg.norm(res),flush=True)
AA=np.zeros((S.npar,S.npar))
for b in S.blocks:
    Fm=b['F'].reshape(len(b['params']),-1);AA[np.ix_(b['params'],b['params'])]+=Fm@Fm.T
z=np.linalg.lstsq(AA,res,rcond=1e-13)[0]
AtQ=np.zeros(S.npar)
for i,b in enumerate(S.blocks): Qs[i]=Qs[i]+np.tensordot(z[b['params']],b['F'],1);AtQ[b['params']]+=np.einsum('ij,pij->p',Qs[i],b['F'])
print('residual after correction %.3e'%np.linalg.norm(S.c-float(lam)*S.n-AtQ),flush=True)
blocks=[];mineig=np.inf
for Q,b in zip(Qs,S.blocks):
    if b['real']: Qc=Q;fac=1
    else: m=Q.shape[0]//2;Qc=Q[:m,:m]+1j*Q[m:,:m];fac=2
    Qc=(Qc+Qc.conj().T)/2;e=np.linalg.eigvalsh(Qc);mineig=min(mineig,e[0]/e[-1])
    blocks.append(dict(rows=[(list(A),list(B)) for A,B in b['rows']],W=np.ascontiguousarray(np.conj(b['V'])),Q=fac*Qc.T))
print('smallest Gram eigenvalue ratio %.3e'%mineig,flush=True)
G=group_closure(pick,len(coords))
pickle.dump(dict(name=name,coords=coords,group=[(list(map(int,p)),list(map(int,c)),int(cj)) for (p,c,cj) in G],lam=str(lam),blocks=blocks),open('cert_%s.pkl'%name,'wb'))
print('wrote cert_%s.pkl'%name,flush=True)
