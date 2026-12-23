"""local.py with 28 I replaced by 32 I. Entry pairs encode a + b phi, phi^2 = 1 + phi."""
from itertools import product
from collections import Counter
def add(x,y):return x[0]+y[0],x[1]+y[1]
def mul(x,y):
 a,b=x;c,d=y
 return a*c+b*d,a*d+b*c+b*d
def sign(x):
 a,b=x
 a=2*a+b
 if b>=0:return a>=0 or 5*b*b>=a*a
 return a>=0 and a*a>=5*b*b
def cosine(t):return [(2,0),(-1,1),(0,-1),(0,-1),(-1,1)][t%5]
V=[x for x in product(range(5),repeat=2) if any(x)]
count=Counter()
for a,b,c,d in product(range(5),repeat=4):
 rows=[]
 for i,j in V:
  r=6*a*i+2*b*j;s=2*b*i+2*c*j;t=2*c*i+6*d*j
  if (r*t-s*s)%5==0:break
  rows.append((i,j,r,s,t))
 else:
  G={w:[(-32,0),(0,0),(-32,0)] for w in V}
  for i,j,r,s,t in rows:
   for l,m in V:
    x,y=(-(r*l+s*m))%5,(-(s*l+t*m))%5
    A=cosine(3*(x*(i+l)+y*(j+m)))
    B=cosine(3*(x*(i-l)+y*(j-m)))
    h=G[x,y]
    for k,z in enumerate((mul(A,A),mul(A,B),mul(B,B))):h[k]=add(h[k],z)
  for X,Y,Z in G.values():
   assert sign(X) and sign(Z) and sign(add(mul(X,Z),mul((-1,0),mul(Y,Y))))
  count[sum((a+b*i+c*i*i+d*i**3)%5==0 for i in range(5))+(d==0)]+=1
assert count=={0:160,3:80}
print('PASS',count,'and 5760 Gram bounds')
