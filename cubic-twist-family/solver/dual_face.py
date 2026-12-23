import numpy as np, pickle, scipy.linalg as sl, time
from qw import QW
from v2sdp import Fam
from fractions import Fraction as Fr
f=(1,0,1,1);S=Fam(f,4);D=pickle.load(open('exact_v2_setup.pkl','rb'));blocks=D['blocks']
lam=49/625;c=S.pr-lam*S.n
def cplx(M): return np.array([[complex(x) for x in r] for r in M])
Fs=[];Vs=[];keep=[]
for bi,(b,F) in enumerate(zip(blocks,S.F)):
    if not b['V']: continue
    V=cplx(b['V']).T                      # k x m complex
    Ve=np.block([[V.real,-V.imag],[V.imag,V.real]])
    Fs.append(np.einsum('ai,jab,bk->jik',Ve,F,Ve,optimize=True));Vs.append(V);keep.append(bi)
print('blocks kept',len(keep),'face sizes',sorted({len(V[0]) for V in Vs}))
def phi(x):
    v=c@x
    for F in Fs:
        G=np.tensordot(x,F,1);C,info=sl.lapack.dpotrf(G,lower=1)
        if info: return np.inf
        v-=2*np.log(np.diag(C)).sum()
    return v
x=S.value(np.ones(5)/np.sqrt(25))*0
rng=np.random.default_rng(0)
x=np.mean([S.value((lambda v:v/np.sqrt(5*np.sum(abs(v)**2)))(rng.normal(size=5)+1j*rng.normal(size=5))) for _ in range(3000)],axis=0)
ss=np.exp(np.linspace(-10,40,501));vals=[phi(s*x) for s in ss];x=ss[int(np.argmin(vals))]*x;print('start phi',phi(x))
for it in range(200):
    g=c.copy();H=np.zeros((len(c),len(c)))
    for F in Fs:
        G=np.tensordot(x,F,1);Ci=np.linalg.inv(np.linalg.cholesky(G));X=(Ci@F@Ci.T).reshape(len(c),-1);k=len(G);g-=X[:,::k+1].sum(1);H+=X@X.T
    dx=-np.linalg.solve(H,g);dec=-g@dx;f0=phi(x);st=1. if dec<.5 else 1/(1+np.sqrt(dec))
    while not (np.isfinite(phi(x+st*dx)) and phi(x+st*dx)<=f0+1e-12*abs(f0)): st*=.5
    x=x+st*dx
    if it%10==0 or dec<1e-24: print('it %d dec %.2e |g| %.2e'%(it,dec,np.linalg.norm(g)),flush=True)
    if dec<1e-24:break
# complex S_b = (V^* M(x) V)^{-1}  (embedded inverse -> complex)
Ss=[]
for F,V in zip(Fs,Vs):
    G=np.tensordot(x,F,1);Gi=np.linalg.inv(G);m=len(V[0]);Sb=Gi[:m,:m]+1j*Gi[m:,:m];Ss.append((Sb+Sb.conj().T)/2)
pickle.dump(dict(keep=keep,S=Ss,x=x),open('dual_face.pkl','wb'))
print('min eigenvalues of S_b:',min(np.linalg.eigvalsh(Sb)[0] for Sb in Ss),' max',max(np.linalg.eigvalsh(Sb)[-1] for Sb in Ss))
