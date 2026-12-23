import numpy as np, itertools as it
from scipy.optimize import minimize
w=np.exp(2j*np.pi/5);pts=[(s,t) for s in range(5) for t in range(5)];rng=np.random.default_rng(11)
def weyl_P(psi):
    z=psi.reshape(5,5);tot=0.0
    for a in pts:
        c=np.conj(z)*np.roll(np.roll(z,a[0],0),a[1],1);tot+=np.sum(np.abs(np.fft.fft2(c))**4)
    return tot/25/np.sum(np.abs(psi)**2)**4
mons=[(i,j) for i in range(4) for j in range(4) if i+j<=3]          # 10 monomials of degree <= 3
dirs=[(1,0),(0,1),(1,1),(1,2),(1,3),(1,4)]
worst=1
for trial in range(24):
    coef=rng.integers(0,5,size=len(mons));L=dirs[trial%6]
    cval=np.array([sum(int(cf)*s**i*t**j for cf,(i,j) in zip(coef,mons))%5 for (s,t) in pts])
    # coset label of x for direction L: a linear functional vanishing on L
    lab=np.array([(L[1]*s-L[0]*t)%5 for (s,t) in pts])
    ph=w**cval
    obj=lambda r:weyl_P(ph*(r[:5]+1j*r[5:])[lab])
    best=min(minimize(obj,rng.normal(size=10),method='L-BFGS-B',options={'maxiter':2000,'ftol':1e-15}).fun for _ in range(12))
    worst=min(worst,best)
    print('c coefficients',coef,' direction',L,' min P found %.10f'%best)
print('smallest value over all trials %.10f   49/625 = %.10f'%(worst,49/625))
