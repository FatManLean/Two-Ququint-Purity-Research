import sys, numpy as np
from engine import Level
from proj import sizes
lam=float(sys.argv[2]);t=int(sys.argv[3]);L=Level(5,t)
h=np.load(sys.argv[4])['h'] if len(sys.argv)>4 else np.load('basis_5_6.npz')['h']
y=np.load(sys.argv[1])['y'] if sys.argv[1]!='haar' else h
ym=(1-lam)*y+lam*h;sc=2.0**(50-int(np.ceil(np.log2(np.abs(ym).max()))));Y=np.round(ym*sc).astype(np.int64)
A=L.M.a[:,:t].astype(np.int64);reps=np.array([[A[i],A[j]] for i,j in L.cre])
out=sys.argv[5] if len(sys.argv)>5 else 'cert.npz';np.savez_compressed(out,Y=Y,reps=reps,lam=lam);print('saved',out,'max',np.abs(Y).max(),'classes',len(Y))
