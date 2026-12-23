# Floating-point checks from the Weyl definition: six-direction identity, cubic values, linear constant, Section 4 and 5 constants of SupportGap.md
import numpy as np, itertools as it
rng=np.random.default_rng(1); w=np.exp(2j*np.pi/5)
pts=[(x,y) for x in range(5) for y in range(5)]
def P(z):  # z[x,y]; direct Weyl sum
    s=0
    for a in range(5):
        for b in range(5):
            A=np.conj(z)*np.roll(z,(-a,-b),(0,1))
            s+=(abs(np.fft.fft2(A))**4).sum()
    return s/25
def sh(F,u): return np.roll(F,(-u[0],-u[1]),(0,1))
def R(F,u,v): return (F*sh(F,((u[0]+v[0])%5,(u[1]+v[1])%5))*np.conj(sh(F,u)*sh(F,v))).sum()
dirs=[(1,0),(0,1),(1,1),(1,2),(1,3),(1,4)]
def EL(F,L):
    S=(abs(F)>0).astype(float);k=S.sum();mu=k*(k-1)/24
    M=(1,0) if L!=(1,0) else (0,1)
    m=lambda c,p:(c*p[0]%5,c*p[1]%5)
    E=0
    for i in(1,2): E+=((S*sh(S,m(i,L))).sum()-mu)**2
    E+=abs(R(F,L,L))**2+2*abs(R(F,L,m(2,L)))**2+abs(R(F,m(2,L),m(2,L)))**2
    for i in(1,2):
        for t in(1,2):
            for s in range(5):
                v=((s*L[0]+t*M[0])%5,(s*L[1]+t*M[1])%5); E+=abs(R(F,m(i,L),v))**2
    return E
err=0
for _ in range(300):
    k=rng.integers(1,26);S=np.zeros(25);S[rng.permutation(25)[:k]]=1
    F=S.reshape(5,5)*w**rng.integers(0,5,(5,5));d=k*(k-1)
    err=max(err,abs(k**4*P(F/np.sqrt(k))-(k*k+d*d/12+4*sum(EL(F,L) for L in dirs))))
print('six-direction identity max err',err)
# Hessian constant
X,Y=np.meshgrid(range(5),range(5),indexing='ij')
def ok(A,B,C,D):
    return all(((6*A*i+2*B*j)*(2*C*i+6*D*j)-(2*B*i+2*C*j)**2)%5 for i,j in pts if i or j)
cub=[c for c in it.product(range(5),repeat=4) if ok(*c)]
print('passing cubics',len(cub), 'all P=49/625:',max(abs(P(w**((A*X**3+B*X*X*Y+C*X*Y*Y+D*Y**3)%5)/5)-49/625) for A,B,C,D in cub))
bad=[c for c in it.product(range(5),repeat=4) if not ok(*c)]
print('smallest P among failing cubics',min(P(w**((A*X**3+B*X*X*Y+C*X*Y*Y+D*Y**3)%5)/5) for A,B,C,D in bad))
def chi(f,g): return np.array([np.fft.fft2(np.conj(f)*np.roll(g,(-a,-b),(0,1))).ravel() for a in range(5) for b in range(5)])
lo=9e9
for j in rng.permutation(len(cub))[:40]:
    A,B,C,D=cub[j];c=w**((A*X**3+B*X*X*Y+C*X*Y*Y+D*Y**3)%5)/5
    a=chi(c,c);rows=[]
    for p,q in pts:
        if p==q==0: continue
        for f in(1,1j):
            h=f*c*w**(p*X+q*Y); T=chi(c,h)+chi(h,c); rows.append((2*(np.conj(a)*T).real)[1:].ravel())
    M=np.array(rows); ev=np.linalg.eigvalsh(M@M.T)[0]*25; lo=min(lo,ev)
print('min 25||L||^2 (local32.py proves >=64):',lo)
from math import *
t=1/45
print('tan(1/48)<=1/45',tan(1/48)<=t,'| bracket',sqrt(56)/5-t*(2*sqrt(50)+4)-2*t*t*sqrt(50)-6*t**3,'>1 | subtract',sqrt(2/25)*(1+t*t)*(2+5*t),'<1')
print('speed^2',4*(50/26+4/sqrt(13)*sqrt(1+24/26+sqrt(24/13))),'<16 | length',(sqrt(1/13)-sqrt(12/325))/4,'>',1/48)
print('ray count',(6**25-1)//5, (6**25-1)%5)
