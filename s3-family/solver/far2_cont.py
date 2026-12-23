import sys
sys.argv=[sys.argv[0],'0.99774','6']
exec(open('far2.py').read().split("if __name__=='__main__':")[0])
st=pickle.load(open('far2_state.pkl','rb'));rho2=1e3*(h@h);cuts=[CutBlock(p) for p in parts]
for cb,W in zip(cuts,st['W']):
    if W.shape[1]: cb.add(W)
u=st['u'];tau=st['tau'];nu0=sum(len(b) for b in R.blocks)+1;t0=time.time();best=-1;q=6
for rnd in range(int(sys.argv[3]) if len(sys.argv)>3 else 40):
    u,dec,its=center(u,tau,cuts,rho2,maxit=100,tol=1e-10);y=h+B@u;nu=nu0+sum(cb.W.shape[1] for cb in cuts)
    lb=c@y-(nu-1)/tau if dec<1e-6 else float('nan')
    if lb==lb and lb>best: best=lb;pickle.dump(dict(u=u,tau=tau,W=[cb.W for cb in cuts],lb=lb),open('far2_best.pkl','wb'))
    mins=[];added=0
    for cb in cuts:
        L=loc_eval(cb.part,y);e,V=np.linalg.eigh(L);sc=abs(e).max();mins.append(e[0]/sc)
        neg=np.flatnonzero(e<-1e-10*sc)[:q]
        if len(neg): added+=cb.add(V[:,neg])
    print('rnd %d tau %.2e value %.10f lower %.10f best %.10f dec %.0e/%d locmin %.1e added %d dims %s %.0fs'%(rnd,tau,c@y,lb,best,dec,its,min(mins),added,[cb.W.shape[1] for cb in cuts],time.time()-t0),flush=True)
    if added:
        th=0.
        while not np.isfinite(bar((1-th)*u,cuts,rho2)): th=th+0.02 if th<0.9 else 1-(1-th)/2
        u=(1-th)*u
        if th>0: tau/=2
    else:
        if (nu-1)/tau<2e-7: break
        tau*=3
