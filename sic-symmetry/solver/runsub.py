import sys, numpy as np, pickle, time
from msub import Sub, solve
from symfind import find
from spaces import class31, class16
name=sys.argv[1]
coords={'c31_0':lambda:class31(0),'c31_1':lambda:class31(1),
        'c16_0':lambda:class16(2,0),'c16_2':lambda:class16(2,2),'c16_3':lambda:class16(2,3),
        'c17_0':lambda:class16(1,0),'c17_1':lambda:class16(1,1),'c17_4':lambda:class16(1,4)}[name]()
syms=find(coords);rng=np.random.default_rng(0)
gens=[(p,c,cj) for (p,c,cj,info) in syms]
diag=[(p,c,cj) for (p,c,cj,info) in syms if info[0]=='grading']
rest=[g for g in gens if g not in diag]
pick=diag+[rest[i] for i in rng.choice(len(rest),size=min(8,len(rest)),replace=False)]
print(name,'dim',len(coords),' symmetries found',len(syms),' generators used',len(pick),flush=True)
S=Sub(coords,pick)
# check P coefficients against direct evaluation
for _ in range(2):
    a=rng.normal(size=len(coords))+1j*rng.normal(size=len(coords))
    Y=S.vec(a);val=sum(complex(np.dot(cnt,np.exp(2j*np.pi*np.arange(15)/15)))*Y[S.pid(A,B)] for (A,B),cnt in S.P.items()).real
    N=float(np.sum(S.size*abs(a)**2));print('  P check: polynomial %.12f  direct %.12f'%(val/N**4,S.P_of(a)),flush=True)
# random local minimum for comparison
Ys=0
for _ in range(400):
    a=rng.normal(size=len(coords))+1j*rng.normal(size=len(coords));a/=np.sqrt(np.sum(S.size*abs(a)**2));Ys=Ys+S.vec(a)
x0=S.project(Ys/400);print('  start: P %.6f  N %.6f'%(S.c@x0,S.n@x0),flush=True)
val,x=solve(S,x0,tol=1e-9,stop_lower=float(sys.argv[2]) if len(sys.argv)>2 else None,save='x_%s.npy'%name)
print('RESULT',name,'relaxation %.10f   1/13 = %.10f   margin %.3e'%(val,1/13,val-1/13))
pickle.dump(dict(x=x,val=val,pick=pick,coords=coords),open('sub_%s.pkl'%name,'wb'))
