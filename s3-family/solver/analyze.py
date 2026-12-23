from vsos import *
import sys
Z3=perm(lambda q:mul(zeta,q));Fr=perm(frob);mu=next(a for a in pts if pw(a,12)==(1,0) and pw(a,4)!=(1,0) and pw(a,6)!=(1,0))
S=Space([Z3,Fr],[lambda q:mul(mu,q)]);R=Relax(S,4,log=lambda *a,**k:None)
y=np.load('v_S3_4.npz')['y'];n=R.n;pr=R.pr;print('n.y',n@y,'P',pr@y)
# exact moments of the minimizer z = w^{Tr x^3}/5 , class averaged = moments of orbit-averaged measure
z=np.array([w5**tr(pw(q,3)) for q in pts])/5;w=np.array([z[o[0]] for o in S.orb]);assert np.allclose(w[S.of],z)
ys=np.zeros(R.nc);cnt=np.zeros(R.nc)
for (A,B),c in R.cls.items():
    ys[c]+=(np.prod(w[list(A)])*np.prod(np.conj(w[list(B)]))).real;cnt[c]+=1
ys/=cnt;print('minimizer: n.ys',n@ys,'P',pr@ys,'|y-ys|',abs(y-ys).max(),'max|ys|',abs(ys).max())
for b in R.blocks:
    M=y[b];e=np.linalg.eigvalsh(M);Ms=ys[b];es=np.linalg.eigvalsh(Ms)
    print('block',len(b),'rank of minimizer moments',(es>1e-9*es[-1]).sum(),'  solution eigs top',np.round(e[-6:][::-1]/e[-1],8),' next',e[-7]/e[-1] if len(e)>6 else '')
print('--- spectrum counts of M(y) (relative to top) and of Q = M^-1 (relative to top) ---')
tot=0
for b in R.blocks:
    M=y[b];e=np.linalg.eigvalsh(M);rel=e/e[-1];q=1/e;qr=q/q.max()
    big=(qr>1e-6).sum();tot+=big
    print(len(b),'M eig rel: min %.1e'%rel[0],' counts >1e-4 %d >1e-8 %d >1e-12 %d'%((rel>1e-4).sum(),(rel>1e-8).sum(),(rel>1e-12).sum()),'| Q rank (rel>1e-6):',big,' Q top rel',np.round(np.sort(qr)[::-1][:big+2],8))
print('total Q rank',tot)
