"""Moment relaxation on the 5-dim family z(s,t) = w^{f(s,t)} g(t) (complex Hermitian moments)."""
import numpy as np, itertools as it, scipy.linalg as sl, time, sys
from collections import defaultdict
w5=np.exp(2j*np.pi/5);P5=range(5);pts=[(s,t) for s in P5 for t in P5]
def cwr(n,k): return list(it.combinations_with_replacement(range(n),k))
def poly_P(f):
    A,B,C,D=f;F=lambda s,t:(A*s**3+B*s*s*t+C*s*t*t+D*t**3)%5
    Rs={}
    for u in pts:
        for v in pts:
            d=defaultdict(complex)
            for (s,t) in pts:
                a=(s,t);b=((s+u[0]+v[0])%5,(t+u[1]+v[1])%5);c=((s+u[0])%5,(t+u[1])%5);e=((s+v[0])%5,(t+v[1])%5)
                ph=(F(*a)+F(*b)-F(*c)-F(*e))%5
                d[(tuple(sorted((a[1],b[1]))),tuple(sorted((c[1],e[1]))))]+=w5**ph
            Rs[u,v]={k:x for k,x in d.items() if abs(x)>1e-12}
    Pd=defaultdict(complex)
    for d in Rs.values():
        for (I,J),x in d.items():
            for (K,L),y in d.items(): Pd[(tuple(sorted(I+L)),tuple(sorted(J+K)))]+=x*np.conj(y)
    return {k:x for k,x in Pd.items() if abs(x)>1e-9}
def grade(I): return (sum(I)%5,sum(t*t for t in I)%5)
class Fam:
    def __init__(s,f,t=4):
        s.f=f;s.t=t;s.P=poly_P(f);M=cwr(5,t)
        # variables: balanced pairs (I,J); relations: shift (I,J)->(I+1,J+1), antiunitary (I,J)->(-J,-I); Hermitian (J,I)=conj
        sh=lambda I,k:tuple(sorted((a+k)%5 for a in I));ng=lambda I:tuple(sorted((-a)%5 for a in I))
        s.key={};reps=[]
        for I in M:
            for J in M:
                if grade(I)!=grade(J) or (I,J) in s.key:continue
                c=len(reps);reps.append((I,J));orb={(I,J)};fr=[(I,J)]
                while fr:
                    nf=[]
                    for a,b in fr:
                        for x in ((sh(a,1),sh(b,1)),(ng(b),ng(a))):
                            if x not in orb:orb.add(x);nf.append(x)
                    fr=nf
                for x in orb: s.key[x]=c
        s.nc=len(reps);s.reps=reps
        # Hermitian partner of each class
        s.partner=np.array([s.key[(J,I)] for I,J in reps]);s.selfconj=s.partner==np.arange(s.nc)
        # real parametrization: class c value = x[re[c]] + i*sgn*x[im[c]]
        s.re=np.zeros(s.nc,int);s.im=-np.ones(s.nc,int);s.sg=np.ones(s.nc);nv=0
        for c in range(s.nc):
            p=s.partner[c]
            if p<c: s.re[c]=s.re[p];s.im[c]=s.im[p];s.sg[c]=-1;continue
            s.re[c]=nv;nv+=1
            if p!=c: s.im[c]=nv;nv+=1
        s.nv=nv
        # objective and normalisation as real linear functionals of x
        s.pr=np.zeros(nv);s.n=np.zeros(nv)
        from math import factorial
        def mono(A):
            r=factorial(len(A))
            for k in set(A): r//=factorial(A.count(k))
            return r
        for (I,J),a in s.P.items():
            if grade(I)!=grade(J): assert abs(a)<1e-9;continue
            for E in cwr(5,t-4): s.addlin(s.pr,s.key[(tuple(sorted(I+E)),tuple(sorted(J+E)))],a*mono(E)*5**(t-4))
        for I in M: s.addlin(s.n,s.key[(I,I)],mono(I)*5**t)      # N = 5 sum |w|^2
        assert np.allclose(s.pr[s.selfconj_idx()] if 0 else 0,0)
        # blocks: Hermitian, rows (A,B) |A|=l |B|=t-l grouped by grade(A)-grade(B)
        s.blocks=[]
        for l in range((t+1)//2,t+1):
            sec=defaultdict(list)
            for A in cwr(5,l):
                for B in cwr(5,t-l): ga,gb=grade(A),grade(B);sec[((ga[0]-gb[0])%5,(ga[1]-gb[1])%5)].append((A,B))
            for k,rows in sorted(sec.items()):
                cls=np.array([[s.key[(tuple(sorted(A+D)),tuple(sorted(B+C)))] for (C,D) in rows] for (A,B) in rows])
                s.blocks.append((l,k,rows,cls))
        s.F=[s.embed(cls) for (_,_,_,cls) in s.blocks]
    def selfconj_idx(s): return s.selfconj
    def addlin(s,vec,c,a):
        # functional value a*y_c contributes Re(a*y_c) when paired with its conjugate partner; we use L(P) = sum a_IJ y_IJ (real total)
        vec[s.re[c]]+=a.real if np.iscomplexobj(a) else a
        if s.im[c]>=0: vec[s.im[c]]+=-(a.imag if np.iscomplexobj(a) else 0)*s.sg[c]
    def embed(s,cls):
        """real-embedded block [[Re,-Im],[Im,Re]] as tensor over real variables: F[j] matrices"""
        k=len(cls);F=np.zeros((s.nv,2*k,2*k))
        for i in range(k):
            for j in range(k):
                c=cls[i,j];r=s.re[c];im=s.im[c];sg=s.sg[c]
                F[r,i,j]+=1;F[r,k+i,k+j]+=1
                if im>=0: F[im,k+i,j]+=sg;F[im,i,k+j]-=sg
        return F
    def value(s,w):
        """x for a single state w (normalised), for checks"""
        x=np.zeros(s.nv);cnt=np.zeros(s.nv)
        for (I,J),c in s.key.items():
            v=np.prod(w[list(I)])*np.prod(np.conj(w[list(J)]))
            r=s.re[c];x[r]+=v.real;cnt[r]+=1
            if s.im[c]>=0: x[s.im[c]]+=v.imag*s.sg[c];cnt[s.im[c]]+=1
        return x/cnt
def barrier_solve(Fs,c,n,x0,tol=1e-10,log=print,mult=1e3):
    """min c.x s.t. n.x=1, sum_j x_j F_j PSD for each block"""
    nv=len(c);U,S_,Vt=np.linalg.svd(n[None,:]);B=Vt[1:].T;x0=x0/(n@x0);m=B.shape[1]
    Fb=[np.tensordot(B.T,F,1) for F in Fs];F0=[np.tensordot(x0,F,1) for F in Fs];cu=B.T@c;rho2=mult*(x0@x0);u=np.zeros(m)
    def mats(u): return [f0+np.tensordot(u,fb,1) for f0,fb in zip(F0,Fb)]
    def bar(u):
        q=rho2-u@u
        if q<=0:return np.inf
        v=-np.log(q)
        for M in mats(u):
            C,info=sl.lapack.dpotrf(M,lower=1)
            if info:return np.inf
            v-=2*np.log(np.diag(C)).sum()
        return v
    assert np.isfinite(bar(u))
    Nd=sum(len(f) for f in F0)+1;tau=Nd/abs(c@x0);t0=time.time();val=c@x0
    while True:
        stop=False
        for it_ in range(100):
          try:
            g=tau*cu.copy();H=np.zeros((m,m))
            for M,fb in zip(mats(u),Fb):
                Ci=np.linalg.inv(np.linalg.cholesky(M));G=(Ci@fb@Ci.T).reshape(m,-1);k=len(M);g-=G[:,::k+1].sum(1);H+=G@G.T
            q=rho2-u@u;g+=2*u/q;H+=2*np.eye(m)/q+4*np.outer(u,u)/q**2
            dx=-np.linalg.solve(H,g);dec=-g@dx;f0=tau*cu@u+bar(u);st=1.
            if not dec>=0: stop=True;break
            while st>1e-10 and not (np.isfinite(bar(u+st*dx)) and tau*cu@(u+st*dx)+bar(u+st*dx)<=f0-.1*st*dec): st*=.5
            u_new=u+st*dx
            if not np.isfinite(bar(u_new)): stop=True;break
            u=u_new
            if dec<1e-9:break
          except np.linalg.LinAlgError:
            stop=True;break
        if stop:
            log('  stopped at tau %.2e: numerical limit reached; keeping the previous value'%tau);break
        val=c@(x0+B@u)
        log('  tau %.2e value %.12f lower %.12f dec %.1e %.1fs'%(tau,val,val-(Nd-1)/tau,dec,time.time()-t0),flush=True)
        if Nd/tau<tol*abs(val):break
        tau*=5
    return val,x0+B@u,tau,u
if __name__=='__main__':
    f=tuple(int(a) for a in sys.argv[1].split(','));t=int(sys.argv[2])
    S=Fam(f,t);print('cubic',f,'degree',2*t,'real variables',S.nv,'blocks',len(S.blocks),'max block',max(len(b[2]) for b in S.blocks))
    rng=np.random.default_rng(0)
    for _ in range(2):
        w=rng.normal(size=5)+1j*rng.normal(size=5);w/=np.sqrt(5*np.sum(abs(w)**2))
        from v2fam import P as Pz
        ph=np.array([w5**((f[0]*s**3+f[1]*s*s*tt+f[2]*s*tt*tt+f[3]*tt**3)%5) for s,tt in pts]);z=ph*np.array([w[tt] for s,tt in pts])
        x=S.value(w);print('  check: purity %.12f  row %.12f  N row %.12f'%(Pz(z),S.pr@x,S.n@x))
    # Haar start: average of random states
    x0=np.mean([S.value((lambda v:v/np.sqrt(5*np.sum(abs(v)**2)))(rng.normal(size=5)+1j*rng.normal(size=5))) for _ in range(4000)],axis=0)
    val,x,tau,u=barrier_solve(S.F,S.pr,S.n,x0);print('BOUND',val)
    np.savez('v2sol_%s_%d.npz'%(sys.argv[1].replace(',',''),t),x=x)
