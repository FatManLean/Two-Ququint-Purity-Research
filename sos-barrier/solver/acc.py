from ball import *
def newton(S,Fs,tau,u,maxit=40,stop=.3):
    c=S.c;m=len(c);it_=0;dec=np.inf
    while it_<maxit:
        it_+=1;q=S.rho2-u@u;g=tau*c+2*u/q;H=2*np.eye(m)/q+4*np.outer(u,u)/q**2
        for f,z in zip(Fs,S.mats(Fs,u)):
            Ci=sl.solve_triangular(np.linalg.cholesky(z),np.eye(len(z)),lower=True);G=np.matmul(np.matmul(Ci,f),Ci.T).reshape(m,-1);g-=G[:,::f.shape[1]+1].sum(1);H+=G@G.T
        sc=1/np.sqrt(np.diag(H));Hs=H*sc[:,None]*sc[None,:]
        dx=-sc*sl.cho_solve(sl.cho_factor(Hs+1e-14*np.eye(m)),sc*g);dec=-g@dx
        if dec<stop: break
        f0=tau*(c@u)+S.bar(Fs,u)
        # exact-ish line search on a grid of growing steps
        best=(f0,0.)
        st=1/(1+np.sqrt(dec))
        while True:
            v=tau*(c@(u+st*dx))+S.bar(Fs,u+st*dx)
            if np.isfinite(v) and v<best[0]: best=(v,st);st*=1.7
            else:break
        if best[1]==0:break
        u=u+best[1]*dx
    return u,dec,it_
def accpm(L,pr,h,B,rho2,specs,q0=90,q=30,g0=1.,gmin=1e-6,tag='',tmax=1e9,cs=None,u=None,log=print,maxit=400,shrink=4.):
    t0=time.time();cs=cs or []
    for l,kn,chi in specs:
        k=KS(L.p)[kn];st=stab(k,L.p);G=[lin(g,L.p) for g in st];b=Block(L,l,k,G,signs(st,L.p)[chi],(l,kn,chi))
        if b.n: cs.append(Cut(b,h,B,q0));log(b.name,b.n,cs[-1].full,'%.0fs'%(time.time()-t0),flush=True)
    S=BIpm(pr@h,pr@B,rho2);u=np.zeros(B.shape[1]) if u is None else u;g=g0
    for it_ in range(maxit):
        Fs=[c.F for c in cs if c.F.shape[1]];N=1+sum(f.shape[1] for f in Fs);tau=N/(g*S.c0);a=1.
        while not np.isfinite(S.bar(Fs,a*u)):a*=.93
        u=(a if a==1. else a*.95)*u
        u,dec,ni=newton(S,Fs,tau,u);y=h+B@u;r=[c.cut(y,q,-1e-9) for c in cs];mv=min(x[0] for x in r);nc=sum(x[1] for x in r)
        log(it_,'g %.1e val %.8f lb %.8f dec %.1e/%d ball %.2f start %.2f viol %.1e cuts %d dim %d %.0fs'%(g,S.c0+S.c@u,S.c0+S.c@u-N/tau*(1+dec**.5),dec,ni,u@u/rho2,a,mv,nc,sum(c.F.shape[1] for c in cs),time.time()-t0),flush=True)
        np.savez(f'acc{tag}.npz',y=y,u=u)
        if dec<1 and mv>-.02:
            if g<gmin and nc==0:break
            g/=shrink
        if time.time()-t0>tmax:break
    S.u=u;S.tau=tau;S.g=g;return S,cs,y
if __name__=='__main__':
    p,t=int(sys.argv[1]),int(sys.argv[2])
    if p==3:
        L=Level(p,t);D=np.load(f'lev_{p}_{t}.npz');n,pr=D['n'],D['pr'];sz=sizes_(L);h,B=basis(D['E'],round(np.trace(D['E'])),n,L);q_,R=np.linalg.qr(B*np.sqrt(sz)[:,None]);B=q_/np.sqrt(sz)[:,None]
    else: L,n,pr,h,B=load(p,t);sz=np.load(f'cols_{p}_{t}.npz')['sz']
    rho2=float(sys.argv[4])*(h*h*sz).sum()
    specs=[(l,f.split(':')[0],int(f.split(':')[1])) for f in sys.argv[3].split(',') for l in range((t+1)//2,t+1)]
    accpm(L,pr,h,B,rho2,specs,q0=int(sys.argv[5]),tag=f'_{p}_{t}',tmax=float(sys.argv[6]))
