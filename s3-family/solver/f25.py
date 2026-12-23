"""F_25 = F_5[s]/(s^2-2); point (x,y) <-> x + y s, index 5x+y."""
import numpy as np, itertools as it
p=5;pts=[(x,y) for x in range(5) for y in range(5)];idx={q:i for i,q in enumerate(pts)}
def mul(a,b): return ((a[0]*b[0]+2*a[1]*b[1])%5,(a[0]*b[1]+a[1]*b[0])%5)
def add(a,b): return ((a[0]+b[0])%5,(a[1]+b[1])%5)
def pw(a,n):
    r=(1,0)
    for _ in range(n): r=mul(r,a)
    return r
def tr(a): return (2*a[0])%5
def frob(a): return (a[0],(-a[1])%5)
def perm(f): return np.array([idx[f(q)] for q in pts])
def orbits(G):
    seen=-np.ones(25,int);o=[]
    for i in range(25):
        if seen[i]<0:
            orb={i};fr=[i]
            while fr:
                n=[]
                for j in fr:
                    for g in G:
                        k=g[j]
                        if k not in orb: orb.add(k);n.append(k)
                fr=n
            for j in orb: seen[j]=len(o)
            o.append(sorted(orb))
    return o,seen
w5=np.exp(2j*np.pi/5)
def purity(z):
    Z=z.reshape(5,5);s=0
    for a in range(5):
        for b in range(5): s+=(abs(np.fft.fft2(Z.conj()*np.roll(Z,(-a,-b),(0,1))))**4).sum()
    return s/25/np.vdot(z,z).real**4
zeta=next(a for a in pts if a!=(1,0) and pw(a,3)==(1,0))
