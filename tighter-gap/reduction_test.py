# Constructive test: random grid with an eligible profile -> build the explicit symmetry -> must land in the scanned set with the same score
import random, itertools as it, sys
import numpy as np
random.seed(7); D=(sys.argv[2].rstrip('/') if len(sys.argv)>2 else '.')+'/'
L=open(D+'groups').read().split('\n');n=int(L[0]);p=1;lab=[];rows=[]
for _ in range(n):
    v=list(map(int,L[p].split()));p+=1;lab.append(tuple(v[:18]));R=[]
    for _ in range(v[18]): r=list(map(int,L[p].split()));p+=1;R.append((r[1],tuple(r[2:])))
    rows.append(R)
jobs={tuple(map(int,l.split())) for l in open(D+'combined')}
def sig(r):
    H=[sum(v>=0 for v in r)]
    for i,j in((1,1),(1,2),(2,2)):
        h=[0]*5
        for x in range(5):
            a,b,c,d=r[x],r[(x+i)%5],r[(x+j)%5],r[(x+i+j)%5]
            if min(a,b,c,d)>=0:h[(a+d-b-c)%5]+=1
        H+=h
    return tuple(H+[sum(r[x]>=0 and r[(x+s)%5]>=0 for x in range(5)) for s in(1,2)])
idx={s:i for i,s in enumerate(lab)}
raw=[r for r in it.product(range(-1,5),repeat=5)];by=[[] for _ in lab]
for r in raw:by[idx[sig(r)]].append(r)
aff=lambda r,m,b:tuple(-1 if v<0 else(v+m*x+b)%5 for x,v in enumerate(r))
canon=lambda r:min(aff(r,m,b) for m in range(5) for b in range(5))
sh=lambda r,s:tuple(r[(x+s)%5] for x in range(5))
w=np.exp(2j*np.pi/5);W=np.array([w**i for i in range(5)]+[0])
def score(g): # directional LHS-RHS of (1), direct from definition
    F=W[np.array(g)].T;k=int((abs(F)>.5).sum());d=k*(k-1);E=0
    for i in(1,2):
        H=F*np.conj(np.roll(F,-i,0));E+=((abs(H)>.5).sum()-d/24)**2
        for s,t in[(1,0),(2,0)]+[(s,t) for t in(1,2) for s in range(5)]:E+=abs((H*np.conj(np.roll(H,(-s,-t),(0,1)))).sum())**2
    return k*k+d*d/12+24*E-.08*k**4
A=np.array(lab)
def elig(t):
    S=A[list(t)].sum(0);k=int(S[0]);d=k*(k-1)
    if k<9:return False
    v=600*k*k+50*d*d-48*k**4+25*((24*S[16]-d)**2+(24*S[17]-d)**2)
    for q,wt in((0,14400),(1,28800),(2,14400)):v+=wt*abs(sum(S[1+5*q+j]*w**j for j in range(5)))**2
    return v<=1e-6
act={}
for a,q,s in it.product(range(1,5),range(5),(1,-1)):
    act[a,q,s]=[idx[sig(tuple(-1 if g[0][1][(a*x)%5]<0 else(s*g[0][1][(a*x)%5]+q*x*x)%5 for x in range(5)))] for g in rows]
N=int(sys.argv[1]);done=0;bad=0;ks={}
while done<N:
    t=tuple(random.randrange(55) for _ in range(5))
    if not elig(t):continue
    g=[random.choice(by[i]) for i in t];e0=score(g);done+=1;k=sum(v>=0 for r in g for v in r);ks[k]=ks.get(k,0)+1
    (a,q,s)=min(act,key=lambda z:sorted(act[z][i] for i in t))
    g=[tuple(-1 if r[(a*x)%5]<0 else(s*r[(a*x)%5]+q*x*x)%5 for x in range(5)) for r in g]
    t=[idx[sig(r)] for r in g]
    c,b=min(((c,b) for c in range(1,5) for b in range(5)),key=lambda z:[t[(z[0]*y+z[1])%5] for y in range(5)])
    g=[g[(c*y+b)%5] for y in range(5)];t=tuple(idx[sig(r)] for r in g)
    good=t in jobs
    # shear+translation: first two moving rows met going 4..0 take the largest translate
    mv=[y for y in range(4,-1,-1) if rows[t[y]][0][0]==5][:2]
    f=next((m,b) for m in range(5) for b in range(5) if all(canon(sh(g[y],m*y+b))==max(canon(sh(g[y],z)) for z in range(5)) for y in mv))
    g=[sh(g[y],f[0]*y+f[1]) for y in range(5)]
    sl=[y for y in range(4,-1,-1) if lab[t[y]][0]>=2][:2]
    def slope(r):return next(m for m in range(5) for b in range(5) if aff(canon(r),m,b)==r)
    m,b=next((m,b) for m in range(5) for b in range(5) if all((slope(g[y])+m*y+b)%5==0 for y in sl))
    g=[aff(g[y],m*y+b,0) for y in range(5)]
    good&=all(canon(g[y]) in {r for _,r in rows[t[y]]} for y in range(5)) and all(slope(g[y])==0 for y in sl)
    good&=abs(score(g)-e0)<1e-6
    bad+=not good
print('grids',done,'failures',bad,'supports',sorted(ks.items()))
