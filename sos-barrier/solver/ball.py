from t57 import *
from proj import sizes as sizes_
import scipy.linalg as sl, pickle
LOG=print if len(sys.argv)>5 else None
class BIpm:
    """min c0+c.u with |u|^2<=rho2 and LMIs I+sum u_j F_j >=0 ; barrier with damped Newton"""
    def __init__(s,c0,c,rho2): s.c0=c0;s.c=c;s.rho2=rho2
    def mats(s,Fs,u): return [np.eye(f.shape[1])+np.tensordot(u,f,1) for f in Fs]
    def bar(s,Fs,u):
        q=s.rho2-u@u
        if q<=0:return np.inf
        v=-np.log(q)
        for z in s.mats(Fs,u):
            C,i=sl.lapack.dpotrf(z,lower=1)
            if i:return np.inf
            v-=2*np.log(np.diag(C)).sum()
        return v
    def solve(s,Fs,tol=1e-6,u=None,log=None,gap0=.03,fac=6.):
        c=s.c;m=len(c);N=1+sum(f.shape[1] for f in Fs);tau=N/(gap0*s.c0)
        if u is None:u=np.zeros(m)
        else:
            a=1.
            while not np.isfinite(s.bar(Fs,a*u)):a*=.9
            u=a*.9*u
        nit=0
        while True:
            for itn in range(80):
                nit+=1;q=s.rho2-u@u;g=tau*c+2*u/q;H=2*np.eye(m)/q+4*np.outer(u,u)/q**2
                for f,z in zip(Fs,s.mats(Fs,u)):
                    Ci=sl.solve_triangular(np.linalg.cholesky(z),np.eye(len(z)),lower=True);G=np.matmul(np.matmul(Ci,f),Ci.T).reshape(m,-1);g-=G[:,::f.shape[1]+1].sum(1);H+=sl.blas.dsyrk(1.,G) if 0 else G@G.T
                sc=1/np.sqrt(np.diag(H));Hs=H*sc[:,None]*sc[None,:]
                dx=-sc*sl.cho_solve(sl.cho_factor(Hs+1e-14*np.eye(m)),sc*g);dec=-g@dx
                f0=tau*(c@u)+s.bar(Fs,u);st=1.;ok=False
                while st>1e-6:
                    v=tau*(c@(u+st*dx))+s.bar(Fs,u+st*dx)
                    if np.isfinite(v) and v<=f0-.05*st*dec+1e-10*abs(f0): ok=True;break
                    st*=.6
                if not ok:
                    if log: log("       line search failed dec",dec,"min eig H",np.linalg.eigvalsh(Hs)[:2],"q",q)
                    break
                u=u+st*dx
                if dec<1e-2:break
            if log: log('     tau %.1e val %.9f dec %.1e its %d'%(tau,s.c0+c@u,dec,nit),flush=True)
            s.ok=dec<.1
            if not s.ok or N/tau<tol*s.c0:break
            tau*=fac
        s.u=u;s.tau=tau;s.gap=N/tau;return s.c0+c@u
class Cut:
    def __init__(s,b,h,B,q0):
        s.b=b;s.N=norm_block(b,h,B);s.B=B;s.n=s.N.shape[1];s.W=np.zeros((s.n,0));s.F=np.zeros((B.shape[1],0,0))
        if s.n<=q0: s.W=np.eye(s.n);s.F=tens(b,B,s.N);s.full=True
        else: s.full=False
    def cut(s,y,q,thr):
        e,V=np.linalg.eigh(s.N.T@s.b.ev(y)@s.N);mn=e[0]
        if s.full:return mn,0
        k=int(min(q,(e<thr).sum()))
        if k:
            X=V[:,:k];X=X-s.W@(s.W.T@X);U,sv,_=np.linalg.svd(X,full_matrices=False);X=U[:,sv>1e-6];k=X.shape[1];A=s.N@X;O=s.N@s.W;w=s.W.shape[1]
            F=np.zeros((s.B.shape[1],w+k,w+k));F[:,:w,:w]=s.F
            for j in range(s.B.shape[1]):
                M=s.b.ev(s.B[:,j])@A;F[j,w:,w:]=A.T@M;F[j,:w,w:]=O.T@M;F[j,w:,:w]=F[j,:w,w:].T
            s.F=(F+F.transpose(0,2,1))/2;s.W=np.hstack([s.W,X])
        return mn,k
def run(L,pr,h,B,rho2,specs,q0=90,q=40,iters=30,tol=1e-5,tag='',tmax=1e9):
    t0=time.time();cs=[]
    for l,kn,chi in specs:
        k=KS(L.p)[kn];st=stab(k,L.p);G=[lin(g,L.p) for g in st];b=Block(L,l,k,G,signs(st,L.p)[chi],(l,kn,chi))
        if b.n: cs.append(Cut(b,h,B,q0));print(b.name,b.n,cs[-1].full,'%.0fs'%(time.time()-t0),flush=True)
    S=BIpm(pr@h,pr@B,rho2);u=None;val=None
    for it_ in range(iters):
        Fs=[c.F for c in cs if c.F.shape[1]];v=S.solve(Fs,tol,u,gap0=.03 if u is None else .003,log=LOG);u=S.u;y=h+B@u;t1=time.time()
        r=[c.cut(y,q,-1e-6) for c in cs]
        print(it_,'val %.9f gap %.1e ok %s |u|2/rho2 %.3f'%(v,S.gap,S.ok,u@u/rho2),'mineig',' '.join('%.0e/%d'%x for x in r),'dims',[c.F.shape[1] for c in cs],'%.0fs'%(time.time()-t0),flush=True)
        np.savez(f'sol{tag}.npz',y=y,u=u,v=v)
        if all(x[1]==0 for x in r) or time.time()-t0>tmax:break
    return S,cs,y
if __name__=='__main__':
    p,t=int(sys.argv[1]),int(sys.argv[2])
    if p==3:
        L=Level(p,t);D=np.load(f'lev_{p}_{t}.npz');n,pr=D['n'],D['pr'];sz=sizes_(L);h,B=basis(D['E'],round(np.trace(D['E'])),n,L)
        Q=B*np.sqrt(sz)[:,None];q_,R=np.linalg.qr(Q);B=q_/np.sqrt(sz)[:,None]
    else:
        L,n,pr,h,B=load(p,t);sz=np.load(f'cols_{p}_{t}.npz')['sz']
    print('orthonormal',abs(B.T@(B*sz[:,None])-np.eye(B.shape[1])).max(),'h perp B',abs((h*sz)@B).max(),'|h|2',(h*h*sz).sum(),flush=True)
    rho2=float(sys.argv[6] if len(sys.argv)>6 else 20)*(h*h*sz).sum()
    fam=sys.argv[3].split(',');specs=[(l,kn,c) for f in fam for l in range((t+1)//2,t+1) for kn,c in [(f.split(':')[0],int(f.split(':')[1]))]]
    run(L,pr,h,B,rho2,specs,tag=f'_{p}_{t}',tmax=float(sys.argv[4]) if len(sys.argv)>4 else 1e9)
