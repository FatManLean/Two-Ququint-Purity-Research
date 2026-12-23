from loc import *
from lmicut import Barrier
import scipy.linalg as sl
Z3=perm(lambda q:mul(zeta,q));Fr=perm(frob);mu=next(a for a in pts if pw(a,12)==(1,0) and pw(a,4)!=(1,0) and pw(a,6)!=(1,0))
S=Space([Z3,Fr],[lambda q:mul(mu,q)]);R=Relax(S,4,log=lambda *a,**k:None)
y=np.load('v_S3_4.npz')['y'];nc=R.nc
z=np.array([w5**tr(pw(q,3)) for q in pts])/5;w1=np.array([z[o[0]] for o in S.orb])
G=np.zeros((nc,nc));Ks=[]
for b in R.blocks:
    e,V=np.linalg.eigh(y[b]);K=V[:,-24:];Ks.append(K);Pi=np.eye(len(b))-K@K.T
    for i in range(len(b)):
        r=b[i];np.add.at(G,(r[:,None],r[None,:]),Pi)
G=(G+G.T)/2;n=R.n/np.linalg.norm(R.n);G+=np.outer(n,n)*np.trace(G)/nc
e,V=np.linalg.eigh(G);print('smallest eigenvalues of face-constraint Gram (relative):',e[:40]/e[-1])
for thr in (1e-12,1e-10,1e-8,1e-6): print(' dim D at threshold',thr,(e/e[-1]<thr).sum())
np.savez('faceG.npz',e=e,V=V)
