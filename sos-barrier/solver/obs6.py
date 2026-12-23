from obstruct import *
import pickle
p,t=5,6;L=Level(p,t);D=np.load('lev_5_6.npz');n,pr=D['n'],D['pr'];Z=np.load('basis_5_6.npz');h,B=Z['h'],Z['B'];sz=sizes_(L) if 0 else None
from proj import sizes
sz=sizes(L);q_,R=np.linalg.qr(B*np.sqrt(sz)[:,None]);B=q_/np.sqrt(sz)[:,None]
print('n.h',n@h,'n.B',abs(n@B).max(),'P haar',pr@h,flush=True)
secs=all_sectors(L,[3,4,5,6])
t0=time.time();cs=[Cut(s,h,B,60) for s in secs];print('whitened',[c.n for c in cs],'%.0fs'%(time.time()-t0),flush=True)
S=BIpm(pr@h,pr@B,10*(h*h*sz).sum());u=np.zeros(B.shape[1]);g=1.;q=12
for it_ in range(300):
    Fs=[c.F for c in cs if c.F.shape[1]];N=1+sum(f.shape[1] for f in Fs);tau=N/(g*S.c0);a=1.
    while not np.isfinite(S.bar(Fs,a*u)):a*=.93
    u=(a if a==1. else a*.95)*u;u,dec,ni=newton(S,Fs,tau,u,maxit=60);y=h+B@u;val=S.c0+S.c@u
    r=[c.cut(y,q,-1e-10) for c in cs];mv=min(x[0] for x in r);nc=sum(x[1] for x in r)
    print(it_,'g %.1e val %.10f lb %.10f dec %.1e/%d viol %.1e dim %d cuts %d %.0fs'%(g,val,val-N/tau*(1+dec**.5),dec,ni,mv,N,nc,time.time()-t0),flush=True)
    np.savez('obs6_sol.npz',y=y,u=u,val=val)
    if dec<1 and mv>-.3*min(1,g)**.5-1e-9:
        if g<1e-7 and mv>-1e-9:break
        g/=4
