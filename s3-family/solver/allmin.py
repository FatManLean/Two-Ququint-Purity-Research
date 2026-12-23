from f25 import *
from scipy.optimize import minimize
import sys
X=np.arange(25);U,V=np.meshgrid(np.arange(25),np.arange(25),indexing='ij')
def addi(a,b): return ((a//5+b//5)%5)*5+(a%5+b%5)%5
I0=X[None,None,:];IUV=addi(addi(U,V)[:,:,None],X[None,None,:]);IU=addi(U[:,:,None],X);IV=addi(V[:,:,None],X)
def P(z):
    R=(z[I0]*z[IUV]*np.conj(z[IU]*z[IV])).sum(2);return (abs(R)**2).sum()/np.vdot(z,z).real**4
Z3=perm(lambda q:mul(zeta,q));Fr=perm(frob);o,of=orbits([Z3,Fr]);m=len(o)
rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 1);found=[]
f=lambda r:P((r[:m]+1j*r[m:])[of])
for s in range(int(sys.argv[1])):
    res=minimize(f,rng.normal(size=2*m),method='L-BFGS-B',options={'maxiter':5000,'ftol':1e-16,'gtol':1e-13})
    if res.fun<0.07840001:
        w=res.x[:m]+1j*res.x[m:];z=w[of];z/=np.linalg.norm(z);j=np.argmax(abs(z));z*=abs(z[j])/z[j]
        if not any(abs(abs(np.vdot(g,z))-1)<1e-6 for g in found): found.append(z)
print('distinct minimizers (up to phase):',len(found))
mags=[np.round(np.sort(abs(z)),4) for z in found]
for z in found[:40]:
    a=abs(z);print(' |z| values',sorted(set(np.round(a,5))),' flat' if np.allclose(a,0.2,atol=1e-6) else '')
np.save('minimizers.npy',np.array(found))
