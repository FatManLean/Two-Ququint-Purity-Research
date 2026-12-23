"""Random local search for the minimum of P on z(s,t) = w^{f(s,t)} g(t), for the six classes."""
import numpy as np
from scipy.optimize import minimize
from v2fam import P, fam, w5, passes
for f in [(1,0,1,1),(1,0,2,0),(0,1,0,0),(1,0,0,0),(0,0,1,0),(0,0,0,0)]:
    ph,yy=fam(f);rng=np.random.default_rng(2026);good=[d for d in range(5) if passes(f[0],f[1],f[2],(f[3]+d)%5)]
    listed=[np.array([w5**((d*t**3+a*t+b*t*t)%5) for t in range(5)])/np.sqrt(5) for d in good for a in range(5) for b in range(5)]
    obj=lambda r:P(ph*(r[:5]+1j*r[5:])[yy]);vals=[];hit=set();other=0
    for s in range(300):
        res=minimize(obj,rng.normal(size=10),method='L-BFGS-B',options={'maxiter':5000,'ftol':1e-16,'gtol':1e-13});vals.append(res.fun)
        if listed and res.fun<0.0784+1e-7:
            g=res.x[:5]+1j*res.x[5:];g/=np.linalg.norm(g);k=max(range(len(listed)),key=lambda i:abs(np.vdot(listed[i],g)))
            if abs(abs(np.vdot(listed[k],g))-1)<1e-5: hit.add(k)
            else: other+=1
    vals=np.array(vals)
    print('cubic %s: lowest of 300 local minima %.10f;'%(f,vals.min()),('runs at 49/625: %d, distinct listed rays found %d of %d, elsewhere %d'%((vals<0.0784+1e-7).sum(),len(hit),len(listed),other)) if listed else 'no cubic-state minimizers in this family',flush=True)
