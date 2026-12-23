from loc import *
from scipy.optimize import minimize
Z3=perm(lambda q:mul(zeta,q));Fr=perm(frob);mu=next(a for a in pts if pw(a,12)==(1,0) and pw(a,4)!=(1,0) and pw(a,6)!=(1,0))
S=Space([Z3,Fr],[lambda q:mul(mu,q)]);R=Relax(S,4,log=lambda *a,**k:None)
y=np.load('v_S3_4.npz')['y'];F=np.load('faceG.npz');D=F['V'][:,:3]
z=np.array([w5**tr(pw(q,3)) for q in pts])/5;w1=np.array([z[o[0]] for o in S.orb])
ys=np.zeros(R.nc);cnt=np.zeros(R.nc)
for (A,B),c in R.cls.items(): ys[c]+=(np.prod(w1[list(A)])*np.prod(np.conj(w1[list(B)]))).real;cnt[c]+=1
ys/=cnt
Ks=[np.linalg.eigh(y[b])[1][:,-24:] for b in R.blocks]
print('ys - y* in face span: residual',np.linalg.norm((ys-y)-D@(D.T@(ys-y)))/np.linalg.norm(ys-y),' coords',D.T@(ys-y))
parts=loc_parts(S,R,w1,np.arccos(np.sqrt(0.99774)))
def feas(a):
    v=y+D@a;return min(np.linalg.eigvalsh(K.T@v[b]@K)[0]/np.linalg.eigvalsh(K.T@y[b]@K)[-1] for K,b in zip(Ks,R.blocks))
def locmin(a):
    v=y+D@a;return min(np.linalg.eigvalsh(loc_eval(p,v))[0]/abs(np.linalg.eigvalsh(loc_eval(p,y))).max() for p in parts)
print('at y*: feas %.3e loc %.3e'%(feas(np.zeros(3)),locmin(np.zeros(3))),' P range check',R.pr@(D), 'n.D',R.n@D)
best=(-1,None)
rng=np.random.default_rng(0);sc=np.linalg.norm(ys-y)
for trial in range(400):
    d=rng.normal(size=3);d/=np.linalg.norm(d)
    # walk along ray until infeasible
    lo,hi=0.,4*sc
    while feas(hi*d)>0: hi*=2
    for _ in range(30):
        mid=(lo+hi)/2
        if feas(mid*d)>=0: lo=mid
        else: hi=mid
    for f in np.linspace(0,1,9)[1:]:
        L=locmin(f*lo*d)
        if L>best[0]: best=(L,f*lo*d)
print('best min-eig of Loc over the optimal face: %.3e at'%best[0],best[1],' feas there %.2e'%feas(best[1]))
res=minimize(lambda a:-locmin(a) if feas(a)>=0 else 1,best[1],method='Nelder-Mead',options={'xatol':1e-12,'fatol':1e-14,'maxiter':3000})
print('refined: max min-eig Loc = %.4e (feas %.2e)'%(-res.fun,feas(res.x)))
