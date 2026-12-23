"""Find monomial Clifford symmetries T = D_q U_g (K) of a monomial subspace: T e_j = zeta15^chi_j e_pi(j)."""
import numpy as np, itertools as it
pts=[(s,t) for s in range(5) for t in range(5)];pi={x:i for i,x in enumerate(pts)}
GL=[np.array(M).reshape(2,2) for M in it.product(range(5),repeat=4) if round(np.linalg.det(np.array(M).reshape(2,2)))%5]
def solve_f5(rows,rhs,nv):
    """solve rows.x = rhs over F5; return a solution or None"""
    A=[list(r)+[b] for r,b in zip(rows,rhs)];r=0;piv=[]
    for c in range(nv):
        p=next((i for i in range(r,len(A)) if A[i][c]%5),None)
        if p is None: continue
        A[r],A[p]=A[p],A[r];iv=pow(A[r][c],3,5);A[r]=[(x*iv)%5 for x in A[r]]
        for i in range(len(A)):
            if i!=r and A[i][c]%5: f=A[i][c];A[i]=[(x-f*y)%5 for x,y in zip(A[i],A[r])]
        piv.append(c);r+=1
    if any(A[i][-1]%5 for i in range(r,len(A))): return None
    x=[0]*nv
    for i,c in enumerate(piv): x[c]=A[i][-1]
    null=[]
    for f in [c for c in range(nv) if c not in piv]:
        v=[0]*nv;v[f]=1
        for i,c in enumerate(piv): v[c]=(-A[i][f])%5
        null.append(v)
    solve_f5.null=null
    return x
def mp_shift(mp): return [mp[x]-x for x in range(25)]
def find(coords,maxn=None):
    k=len(coords);sup=[frozenset(x for x,e in c) for c in coords];sid={s:j for j,s in enumerate(sup)}
    E={x:(j,e%15) for j,c in enumerate(coords) for (x,e) in c}
    found=[]
    for g in GL:
        for b in it.product(range(5),repeat=2):
            mp=[pi[tuple((g@np.array(x)+np.array(b))%5)] for x in pts]
            perm=[]
            ok=True
            for j in range(k):
                img=frozenset(mp[x] for x in sup[j])
                if img not in sid: ok=False;break
                perm.append(sid[img])
            if not ok: continue
            for cj in (0,1):
                # 3 q(y) + chi_j = e_pi(y) -/+ e_j(x)  (mod 15); q(y)=a s^2+b st+c t^2+d s+e t ; unknowns a..e, chi_j's mod-5 part
                rows=[];rhs=[];mod3={};bad=False
                for j in range(k):
                    for (x,e) in coords[j]:
                        y=mp[x];j2,e2=E[y];d=(e2-(-e if cj else e))%15
                        m3=d%3
                        if mod3.setdefault(j,m3)!=m3: bad=True;break
                        s,t=pts[y];row=[s*s%5,s*t%5,t*t%5,s,t]+[1 if jj==j else 0 for jj in range(k)]
                        rows.append(row);rhs.append(((d-m3*10)*2)%5 if False else None)
                        # d = 3*q + chi ; write chi = 3*c5 + 10*?  -> use CRT: d mod 5 determines 3q+chi mod 5
                        rhs[-1]=d%5
                    if bad: break
                if bad: continue
                # equation: 3*q(y) + chi_j = d (mod 5)  => rows scaled: 3*[q coeffs] + chi_j
                rows=[[3*v%5 for v in r[:5]]+r[5:] for r in rows]
                sol=solve_f5(rows,rhs,5+k)
                if sol is None: continue
                qc=sol[:5];c5=sol[5:]
                # chi_j mod 15 from chi mod 5 (=c5) and mod 3 (=mod3[j]):  CRT
                chi=[(-next(v for v in range(15) if v%5==c5[j] and v%3==mod3[j]))%15 for j in range(k)]
                found.append((tuple(perm),tuple(chi),cj,(g.tolist(),b,qc)))
                if cj==0 and perm==list(range(k)) and all(v==0 for v in mp_shift(mp)):
                    for v in solve_f5.null:
                        c5n=v[5:];chin=[(-((3*0+0) if False else 0)+0)%15 for j in range(k)]
                        # homogeneous: 3 q(y) + chi5_j = 0 ; chi mod 3 = 0
                        chin=[(-next(w for w in range(15) if w%5==c5n[j] and w%3==0))%15 for j in range(k)]
                        found.append((tuple(perm),tuple(chin),0,('grading',v[:5])))
    return found
