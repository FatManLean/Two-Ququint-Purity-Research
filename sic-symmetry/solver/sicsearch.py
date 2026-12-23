import numpy as np, sys, time
from scipy.optimize import minimize
from fastP import P_val_grad
seed=int(sys.argv[1]);n=int(sys.argv[2]);rng=np.random.default_rng(seed);vals=[];t0=time.time()
for s in range(n):
    r=minimize(P_val_grad,rng.normal(size=50),jac=True,method='L-BFGS-B',options={'maxiter':20000,'ftol':1e-16,'gtol':1e-12})
    vals.append(r.fun)
    if r.fun<0.0784-1e-9: np.save('below_%d_%d.npy'%(seed,s),r.x)
v=np.array(vals);np.save('vals_%d.npy'%seed,v)
print('seed %d: %d runs in %.0fs  min %.12f  runs at 49/625: %d  below 49/625: %d  between 1/13 and 49/625: %d'%(seed,n,time.time()-t0,v.min(),(np.abs(v-0.0784)<1e-9).sum(),(v<0.0784-1e-9).sum(),((v>1/13+1e-12)&(v<0.0784-1e-9)).sum()))
