"""Moment relaxation of min P on a symmetric subspace z_x = w_{orbit(x)}."""
from f25 import *
from collections import defaultdict
from math import factorial, comb
import itertools as it, sys, time
def addi(a,b): return ((a//5+b//5)%5)*5+(a%5+b%5)%5
def multisets(m,t): return list(it.combinations_with_replacement(range(m),t))
class Space:
    def __init__(s,G,extra_perms=()):
        s.orb,s.of=orbits(G);s.m=len(s.orb);s.size=np.array([len(o) for o in s.orb])
        Nf=lambda q:mul(q,frob(q))[0]          # norm, in F_5
        s.nrm=np.array([Nf(pts[o[0]]) for o in s.orb]);assert all(len({Nf(pts[i]) for i in o})==1 for o in s.orb)
        # orbit permutations induced by AGL maps that preserve the orbit partition
        s.perms=[]
        for f in extra_perms:
            g=perm(f);im=[s.of[g[o[0]]] for o in s.orb]
            assert all(len({s.of[g[i]] for i in o})==1 for o in s.orb);s.perms.append(np.array(im))
        # P as a polynomial in w: dict (A,B) sorted tuples -> coefficient
        R={}
        for u in range(25):
            for v in range(25):
                d=defaultdict(int)
                for x in range(25):
                    A=tuple(sorted((s.of[x],s.of[addi(x,addi(u,v))])));B=tuple(sorted((s.of[addi(x,u)],s.of[addi(x,v)])));d[(A,B)]+=1
                R[u,v]=d
        Pd=defaultdict(int)
        for d in R.values():
            for (A,B),c in d.items():
                for (C,D),e in d.items():
                    Pd[(tuple(sorted(A+D)),tuple(sorted(B+C)))]+=c*e
        s.P=dict(Pd)
    def wt(s,A): return int(sum(s.nrm[list(A)]))%5
class Relax:
    def __init__(s,S,t,log=print):
        s.S=S;s.t=t;m=S.m;t0=time.time()
        Mt=multisets(m,t);s.Mt=Mt
        # classes: balanced (A,B), merged under swap and orbit permutations
        gs=[np.arange(m)]+list(S.perms)
        def close(gs):
            G={tuple(g) for g in gs};fr=list(G)
            while fr:
                n=[]
                for a in fr:
                    for b in list(G)[:50]:
                        c=tuple(np.array(a)[np.array(b)])
                        if c not in G:G.add(c);n.append(c)
                fr=n
            return [np.array(g) for g in G]
        s.G=close(gs)
        s.cls={};reps=[]
        byw=defaultdict(list)
        for A in Mt: byw[S.wt(A)].append(A)
        for w_,L in byw.items():
            for A in L:
                for B in L:
                    if (A,B) in s.cls:continue
                    c=len(reps);reps.append((A,B))
                    for g in s.G:
                        gA=tuple(sorted(g[list(A)]));gB=tuple(sorted(g[list(B)]))
                        s.cls[(gA,gB)]=c;s.cls[(gB,gA)]=c
        s.nc=len(reps);s.reps=reps
        # rows
        f=factorial
        def mono_coef(A): # multinomial t!/prod
            r=f(len(A))
            for k in set(A): r//=f(A.count(k))
            return r
        n=np.zeros(s.nc)
        # N^t = (sum size_o |w_o|^2)^t
        for A in Mt: n[s.cls[(A,A)]]+=mono_coef(A)*np.prod(S.size[list(A)].astype(float))
        pr=np.zeros(s.nc);Mr=multisets(m,t-4)
        for (A,B),c in S.P.items():
            for E in Mr:
                pr[s.cls[(tuple(sorted(A+E)),tuple(sorted(B+E)))]]+=c*mono_coef(E)*np.prod(S.size[list(E)].astype(float))
        s.n=n;s.pr=pr
        # interior point: moments of v uniform on the sphere, w_o = v_o/sqrt(size_o)
        h=np.zeros(s.nc);den=np.prod([m+i for i in range(t)],dtype=float)
        for A in Mt:
            h[s.cls[(A,A)]]=np.prod([f(A.count(k)) for k in set(A)])/den/np.prod(S.size[list(A)].astype(float))
        s.h=h
        # blocks
        s.blocks=[]
        for l in range((t+1)//2,t+1):
            ML=multisets(m,l);MR=multisets(m,t-l);sec=defaultdict(list)
            for A in ML:
                for B in MR: sec[(S.wt(A)-S.wt(B))%5].append((A,B))
            for k,rows in sec.items():
                idx=np.array([[s.cls[(tuple(sorted(A+D)),tuple(sorted(B+C)))] for (C,D) in rows] for (A,B) in rows],np.int32)
                s.blocks.append(idx)
        log('t',t,'m',m,'classes',s.nc,'blocks',sorted([len(b) for b in s.blocks],reverse=True)[:8],'n.h',n@h,'P(h)',pr@h,'%.0fs'%(time.time()-t0),flush=True)
