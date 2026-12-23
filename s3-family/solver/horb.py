from f25 import *
from scipy.optimize import minimize
Z3=perm(lambda q:mul(zeta,q));Fr=perm(frob);o,of=orbits([Z3,Fr]);m=len(o);size=np.array([len(x) for x in o])
E=np.zeros((25,m))
for k,x in enumerate(o): E[x,k]=1/np.sqrt(len(x))
orb=np.load('orbit7.npy')            # 120 minimizers, orthonormal-subspace coordinates
# H = <mu-perm, N-phase, conj>: act on orthonormal coords
mu=next(a for a in pts if pw(a,12)==(1,0) and pw(a,4)!=(1,0) and pw(a,6)!=(1,0))
pm=perm(lambda q:mul(mu,q));Mu=np.zeros((25,25));Mu[pm,np.arange(25)]=1;Mu=E.T@Mu@E
Nph=E.T@np.diag([w5**mul(q,frob(q))[0] for q in pts])@E
def same(a,b): return abs(abs(np.vdot(a,b))-1)<1e-7
lab=-np.ones(len(orb),int);reps=[]
for i in range(len(orb)):
    if lab[i]>=0:continue
    fr=[orb[i]];lab[i]=len(reps);reps.append(i);members=[orb[i]]
    while fr:
        nf=[]
        for v in fr:
            for w in (Mu@v,Nph@v,np.conj(v)):
                j=next(j for j in range(len(orb)) if same(orb[j],w))
                if lab[j]<0: lab[j]=lab[i];nf.append(orb[j])
        fr=nf
print('H-orbits of the 120 minimizers:',len(reps),'sizes',np.bincount(lab))
ov=abs(orb.conj()@orb.T)**2;np.fill_diagonal(ov,0);print('max overlap |<z_g,z_h>|^2 between distinct minimizers:',ov.max())
np.save('reps7.npy',orb[reps])
# min of P on the far region (numerical)
X=np.arange(25);U,V=np.meshgrid(np.arange(25),np.arange(25),indexing='ij')
def addi(a,b): return ((a//5+b//5)%5)*5+(a%5+b%5)%5
I0=X[None,None,:];IUV=addi(addi(U,V)[:,:,None],X[None,None,:]);IU=addi(U[:,:,None],X);IV=addi(V[:,:,None],X)
def P(z):
    R=(z[I0]*z[IUV]*np.conj(z[IU]*z[IV])).sum(2);return (abs(R)**2).sum()/np.vdot(z,z).real**4
cr=0.99774;rng=np.random.default_rng(0);best=1
for trial in range(40):
    g=orb[rng.integers(120)];d=rng.normal(size=m)+1j*rng.normal(size=m);d-=np.vdot(g,d)*g;d/=np.linalg.norm(d)
    th=np.arccos(np.sqrt(cr))
    def f(a):   # points on the cap boundary around g: cos(th) g + sin(th) unit tangent
        t=a[:m]+1j*a[m:];t=t-np.vdot(g,t)*g;t/=np.linalg.norm(t);w=np.cos(th)*g+np.sin(th)*t;return P(E@w)
    res=minimize(f,np.concatenate([d.real,d.imag]),method='L-BFGS-B');best=min(best,res.fun)
print('min P on the boundary of the 1/21-caps: %.10f  (49/625 = 0.0784, excess %.3e)'%(best,best-0.0784))
