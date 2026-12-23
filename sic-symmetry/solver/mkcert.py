import sys, numpy as np, pickle, time, math
from fractions import Fraction
from msub import Sub, Z15
from certsub import build, expand, reynolds, group_closure
name=sys.argv[1];lam=float(Fraction(sys.argv[2]))
d=pickle.load(open('sub_%s.pkl'%name,'rb'));coords=d['coords'];pick=d['pick']
k=len(coords)
S0=Sub(coords,pick,log=lambda *a,**kw:None)
rng=np.random.default_rng(1);Ys=0
for _ in range(400):
    a=rng.normal(size=k)+1j*rng.normal(size=k);a/=np.sqrt(np.sum(S0.size*abs(a)**2));Ys=Ys+S0.vec(a)
x0=S0.project(Ys/400)
import os
if os.path.exists('x_%s.npy'%name) and len(sys.argv)>3:
    xs=np.load('x_%s.npy'%name);x0=xs*float(sys.argv[3])
S,blocks=build(name,coords,pick,lam,x0)
sig=expand(k,blocks,S.M4)
G=group_closure(pick,k);print('group order',len(G))
R=reynolds(sig,k,S.M4,G)
# target: P - lam N^4
nM=len(S.M4);T=np.zeros(nM*nM,complex)
for (A,B),cnt in S.P.items(): T[S.pid(A,B)]+=complex(np.dot(cnt,Z15**np.arange(15)))
for A in S.M4:
    coef=math.factorial(4)
    for j in set(A): coef//=math.factorial(A.count(j))
    T[S.pid(A,A)]-=lam*coef*np.prod(S.size[list(A)].astype(float))
res=R-T;print('max |coef residual| %.3e   sum |residual| %.3e   max|target| %.3e'%(np.abs(res).max(),np.abs(res).sum(),np.abs(T).max()))
blk=[]
for b in blocks:
    Q=b['Q'];Q=(Q+Q.conj().T)/2;blk.append(dict(rows=[(list(A),list(B)) for A,B in b['rows']],W=np.ascontiguousarray(b['W']),Q=Q))
pickle.dump(dict(name=name,coords=coords,group=[(list(map(int,p)),list(map(int,c)),int(cj)) for (p,c,cj) in G],lam=sys.argv[2],blocks=blk),open('cert_%s.pkl'%name,'wb'))
