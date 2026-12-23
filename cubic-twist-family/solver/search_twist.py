"""Random local search for minimizers of P on z(s,t) = w^{f(s,t)} g(t), f = s^3 + s t^2 + t^3."""
import numpy as np
from scipy.optimize import minimize
from v2fam import P, fam, w5
f=(1,0,1,1);ph,yy=fam(f);rng=np.random.default_rng(2026)
listed=[np.array([w5**((d*t**3+a*t+b*t*t)%5) for t in range(5)])/np.sqrt(5) for d in (0,3,4) for a in range(5) for b in range(5)]
obj=lambda r:P(ph*(r[:5]+1j*r[5:])[yy])
vals=[];found=[];other=0
for s in range(500):
    res=minimize(obj,rng.normal(size=10),method='L-BFGS-B',options={'maxiter':5000,'ftol':1e-16,'gtol':1e-13});vals.append(res.fun)
    if res.fun<0.0784+1e-7:
        g=res.x[:5]+1j*res.x[5:];g/=np.linalg.norm(g)
        k=max(range(75),key=lambda i:abs(np.vdot(listed[i],g)))
        if abs(abs(np.vdot(listed[k],g))-1)<1e-5: found.append(k)
        else: other+=1
vals=np.array(vals)
print('starts 500   lowest value %.12f   below 49/625 - 1e-9: %d'%(vals.min(),(vals<0.0784-1e-9).sum()))
print('runs ending within 1e-7 of 49/625: %d   at one of the 75 listed rays: %d (%d distinct)   elsewhere: %d'%((vals<0.0784+1e-7).sum(),len(found),len(set(found)),other))
print('next local minimum values:',np.round(np.unique(np.round(vals[vals>0.0784+1e-7],6))[:6],6))
