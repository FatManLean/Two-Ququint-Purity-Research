"""Exact degree-8 certificate on the family z(s,t) = w^{f(s,t)} g(t), f = s^3 + s t^2 + t^3."""
import numpy as np, itertools as it, pickle, time, scipy.linalg as sl
from fractions import Fraction as Fr
from collections import defaultdict
from qw import QW, real_sign
from v2sdp import Fam, grade, cwr
from v2fam import passes
w5=np.exp(2j*np.pi/5);f=(1,0,1,1);t=4;S=Fam(f,t);t0=time.time()
LAM=Fr(49,625)
# ---------- exact class targets p_C - lam n_C (QW) ----------
def Fpoly(s,tt): return (f[0]*s**3+f[1]*s*s*tt+f[2]*s*tt*tt+f[3]*tt**3)%5
pts=[(s,tt) for s in range(5) for tt in range(5)]
Rc={}
for u in pts:
    for v in pts:
        d=defaultdict(lambda:[0]*5)
        for (s,tt) in pts:
            a=(s,tt);b=((s+u[0]+v[0])%5,(tt+u[1]+v[1])%5);c=((s+u[0])%5,(tt+u[1])%5);e=((s+v[0])%5,(tt+v[1])%5)
            d[(tuple(sorted((a[1],b[1]))),tuple(sorted((c[1],e[1]))))][(Fpoly(*a)+Fpoly(*b)-Fpoly(*c)-Fpoly(*e))%5]+=1
        Rc[u,v]=dict(d)
Pc=defaultdict(lambda:np.zeros(5,dtype=object))
for d in Rc.values():
    for (I,J),x in d.items():
        for (K,L),y in d.items():
            key=(tuple(sorted(I+L)),tuple(sorted(J+K)));acc=Pc[key]
            for i in range(5):
                if x[i]:
                    for j in range(5):
                        if y[j]: acc[(i-j)%5]+=x[i]*y[j]
def toQW(cnt): 
    q=QW()
    for k in range(5):
        if cnt[k]: q=q+QW.wpow(k)*int(cnt[k])
    return q
target=[QW() for _ in range(S.nc)]
for (I,J),cnt in Pc.items():
    if grade(I)!=grade(J):
        assert toQW(cnt).iszero(),'unbalanced coefficient';continue
    target[S.key[(I,J)]]=target[S.key[(I,J)]]+toQW(cnt)
from math import factorial
def mono(A):
    r=factorial(len(A))
    for k in set(A): r//=factorial(A.count(k))
    return r
for I in cwr(5,t): target[S.key[(I,I)]]=target[S.key[(I,I)]]-LAM*(mono(I)*5**t)
print('exact targets built %.0fs'%(time.time()-t0),flush=True)
# ---------- exact kernel bases from the three minimizer representatives ----------
good=[d for d in range(5) if passes(f[0],f[1],f[2],(f[3]+d)%5)]
def mono_val(A,B,expo):   # w^A conj(w)^B for w_t = w^{expo(t)} (scale 1/5 dropped: same span)
    return QW.wpow(sum(expo[a] for a in A)-sum(expo[b] for b in B))
def nullspace_QW(rowsK,k):
    """basis of {v in Q(w)^k : sum_i conj(K[r][i]) v_i = 0 for all r}"""
    M=[[x.conj() for x in r] for r in rowsK];piv=[];R=[row[:] for row in M];r=0
    for c in range(k):
        p=next((i for i in range(r,len(R)) if not R[i][c].iszero()),None)
        if p is None:continue
        R[r],R[p]=R[p],R[r];inv=R[r][c].inv();R[r]=[x*inv for x in R[r]]
        for i in range(len(R)):
            if i!=r and not R[i][c].iszero():
                fct=R[i][c];R[i]=[a-fct*b for a,b in zip(R[i],R[r])]
        piv.append(c);r+=1
    free=[c for c in range(k) if c not in piv];basis=[]
    for fc in free:
        v=[QW() for _ in range(k)];v[fc]=QW((1,0,0,0))
        for i,pc in enumerate(piv): v[pc]=-R[i][fc]
        basis.append(v)
    return basis,len(piv)
blocks=[]
for (l,k,rows,cls) in S.blocks:
    K=[[mono_val(A,B,[(d*tt**3)%5 for tt in range(5)]) for (A,B) in rows] for d in good]
    V,rk=nullspace_QW(K,len(rows));blocks.append(dict(l=l,sec=k,rows=rows,cls=cls,V=V,r=rk))
print('kernels: ranks',sorted({b['r'] for b in blocks}),' face dims',sorted({len(b['V']) for b in blocks}),'%.0fs'%(time.time()-t0),flush=True)
pickle.dump(dict(target=target,blocks=blocks,nc=S.nc,key=S.key,partner=S.partner),open('exact_v2_setup.pkl','wb'))
