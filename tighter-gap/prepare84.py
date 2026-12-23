# Modified from ../prepare.py: cutoff 21/250, supports 7 to 25. Writes groups84 and combined84.
from rows import *
from math import factorial,prod
from functools import cache
def encode(f):
 g=[x for x in range(5) if x in f]
 h=f[g[0]] if g else 0
 m=(f[g[1]]-h)*pow(g[1]-g[0],-1,5)%5 if len(g)>1 else 0
 return tuple((f[x]-h-m*(x-(g or [0])[0]))%5 if x in f else -1 for x in range(5))
groups=defaultdict(list)
for n in range(6):
 for t,F in types(n).items():
  for f in F:
   groups[(n,*t,*(sum((x+d)%5 in f for x in f) for d in [1,2]))].append(encode(f))
labels=list(groups)
G=list(groups.values())
index={f:i for i,g in enumerate(G) for f in g}
def transform(f,a,c,q,s):
 return encode({x:s*f[(a*x+c)%5]+q*x*x for x in range(5) if f[(a*x+c)%5]>=0})
maps=[]
for a,q,s in it.product(range(1,5),range(5),[1,-1]):
 m=[]
 for g in G:
  im={index[transform(f,a,c,q,s)] for f in g for c in range(5)}
  assert len(im)==1
  m.append(im.pop())
 maps.append(m)
def rowmap(f,c):return transform(f,1,c,0,1)
with open('groups84','w') as file:
 print(len(G),file=file)
 for t,g in groups.items():
  assert len(g)==len(set(g))
  print(*t,len(g),file=file)
  for f in g:
   orb={rowmap(f,c) for c in range(5)}
   assert len(orb) in [1,5]
   print(int(f==min(orb)),len(orb),*f,file=file)
ymaps=[[ (a*i+b)%5 for i in range(5)] for a in range(1,5) for b in range(5)]
def candidates():
 for w in it.combinations_with_replacement(range(6),5):
  k=sum(w)
  if k<7 or k>25:continue
  choices=[list(it.combinations_with_replacement([i for i,t in enumerate(labels) if t[0]==n],m)) for n,m in Counter(w).items()]
  A=np.zeros((1,18),np.int64)
  for h in choices:
   D=np.array(labels,dtype=np.int64)[h].sum(1)
   A=(A[:,None,:]+D).reshape(-1,18)
  z=A[:,1:16].reshape(-1,3,5)
  def dot(j):return ((z*np.roll(z,j,axis=2)).sum(2)*[1,2,1]).sum(1)
  v=dot(1)-dot(2)
  S=1000000
  low=(2*dot(0)-dot(1)-dot(2))*S+v*2236068-np.abs(v)
  d=k*(k-1)
  mask=12*(12*low+S*(24*(A[:,16:]**2).sum(1)-2*d*A[:,16:].sum(1)+k*k)-S*105*k**4//1250)+2*d*d*S<=0
  for j in np.flatnonzero(mask):
   a=sum((h[i] for h,i in zip(choices,np.unravel_index(j,[len(h) for h in choices]))),())
   if any(tuple(sorted(m[i] for i in a))<a for m in maps):continue
   for p in sorted(set(it.permutations(a))):
    if all(tuple(p[i] for i in m)>=p for m in ymaps):yield p
with open('combined84','w') as out:
 for p in candidates():print(*p,file=out)
