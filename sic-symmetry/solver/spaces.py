import numpy as np
from symfind import pts, pi
Az=np.array([[2,4],[2,2]]);J=np.array([[1,1],[0,1]])
def class31(m):
    """eigenspace psi(zeta x) = zeta3^m psi(x) of the zeta-permutation (m=0: Fix(zeta))"""
    seen=set();coords=[[(pi[(0,0)],0)]] if m==0 else []
    for x in pts:
        if x==(0,0) or x in seen: continue
        orb=[x];y=x
        for _ in range(2): y=tuple((Az@np.array(y))%5);orb.append(y)
        seen|=set(orb);coords.append([(pi[o],(-5*m*k)%15) for k,o in enumerate(orb)])
    return coords
def class16(qcoef,m):
    """eigenspace (eigenvalue w^m) of U = U_J diag(w^{qcoef s^2}), U|x>=w^{q(x)}|Jx>"""
    q=lambda x:(qcoef*x[0]*x[0])%5
    coords=[]
    for t in range(1,5):
        x=(0,t);e=0;cyc=[]
        for k in range(5):
            cyc.append((pi[x],(3*e)%15));e=(e-m+q(x))%5;x=tuple((J@np.array(x))%5)
        assert x==(0,t) and e==0,'cycle not closed'
        coords.append(cyc)
    for s in range(5):
        if q((s,0))==m%5: coords.append([(pi[(s,0)],0)])
    return coords
def check_eigen(coords,U,lam):
    for c in coords:
        v=np.zeros(25,complex)
        for (x,e) in c: v[x]=np.exp(2j*np.pi*e/15)
        assert np.allclose(U@v,lam*v),'not an eigenvector'
