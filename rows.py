import itertools as it, numpy as np
from collections import defaultdict,Counter
def types(n):
 G=defaultdict(list)
 for pos in it.combinations(range(5),n):
  for z in it.product(range(5),repeat=max(0,n-2)):
   f=dict(zip(pos,[0,0,*z]))
   def count(u,v):
    r=[0]*5
    for x in f:
     y,w,t=(x+u)%5,(x+v)%5,(x+u+v)%5
     if y in f and w in f and t in f:r[(f[x]+f[t]-f[y]-f[w])%5]+=1
    return tuple(r)
   G[count(1,1)+count(1,2)+count(2,2)].append(f)
 return G
