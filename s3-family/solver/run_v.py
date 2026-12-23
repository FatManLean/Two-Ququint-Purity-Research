from vsos import *
from lmi import solve
import sys
Z3=perm(lambda q:mul(zeta,q));Fr=perm(frob);mu=next(a for a in pts if pw(a,12)==(1,0) and pw(a,4)!=(1,0) and pw(a,6)!=(1,0))
spaces={'S3':([Z3,Fr],[lambda q:mul(mu,q)]),'Z3':([Z3],[lambda q:mul(mu,q)])}
name,t=sys.argv[1],int(sys.argv[2]);S=Space(*spaces[name]);R=Relax(S,t)
U,s,Vt=np.linalg.svd(R.n[None,:]);B=Vt[1:].T;h=R.h/(R.n@R.h)
val,u=solve(R.blocks,R.pr,h,B,tol=float(sys.argv[3]) if len(sys.argv)>3 else 1e-8,save=f'u_{name}_{t}.npy');print(name,'degree',2*t,'bound %.10f'%val,' 49/625 = %.10f'%(49/625),' 1/13 = %.10f'%(1/13))
np.savez(f'v_{name}_{t}.npz',y=h+B@u)
