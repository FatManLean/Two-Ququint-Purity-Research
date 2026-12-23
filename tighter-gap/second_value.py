"""Exact purity of a passing homogeneous cubic with one coordinate removed.
Translations and lower-degree phases are Clifford, so removing the origin covers every case.
Integers a, b encode 2 k^4 P = a + b sqrt(5)."""
from itertools import product
from collections import Counter
from fractions import Fraction
V=list(product(range(5),repeat=2))
def passes(a,b,c,d):
 return all(((6*a*i+2*b*j)*(2*c*i+6*d*j)-(2*b*i+2*c*j)**2)%5 for i,j in V if i or j)
def purity(f):
 A=B=0
 for (i,j),(l,m) in product(V,V):
  h=[0]*5
  for x,y in V:
   p,q=(x,y),((x+i)%5,(y+j)%5)
   r,s=((x+l)%5,(y+m)%5),((x+i+l)%5,(y+j+m)%5)
   if p in f and q in f and r in f and s in f:h[(f[p]+f[s]-f[q]-f[r])%5]+=1
  n=[sum(h[t]*h[(t+u)%5] for t in range(5)) for u in range(3)]
  A+=2*n[0]-n[1]-n[2];B+=n[1]-n[2]
 assert B==0
 return Fraction(A,2*len(f)**4)
count=Counter()
for a,b,c,d in product(range(5),repeat=4):
 if passes(a,b,c,d):
  f={(x,y):(a*x**3+b*x*x*y+c*x*y*y+d*y**3)%5 for x,y in V if x or y}
  roots=sum((a+b*i+c*i*i+d*i**3)%5==0 for i in range(5))+(d==0)
  count[roots,purity(f)]+=1
for (r,p),n in sorted(count.items()):print(n,'cubics with',r,'projective roots: P =',p,'=',float(p))
