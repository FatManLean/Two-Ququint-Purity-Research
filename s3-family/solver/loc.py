from vsos import *
def loc_parts(S,R,w1,r,ts=3):
    """Localizing matrices of G = cos^2(r) N - |<z1,z>|^2 times |g|^2, g of bidegree (l,ts-l), l>ts/2.
    Returns list of (rows, terms) where terms = list of (coef, idx) with Loc = sum coef * y[idx] (idx = -1 -> 0)."""
    m=S.m;g=np.diag(np.cos(r)**2*S.size.astype(complex))-np.outer(S.size*np.conj(w1),S.size*w1)
    out=[]
    for l in range(ts,(ts)//2,-1):
        rows=[(A,B) for A in multisets(m,l) for B in multisets(m,ts-l)]
        terms=[]
        for o in range(m):
            for o2 in range(m):
                if abs(g[o,o2])<1e-15:continue
                idx=np.full((len(rows),len(rows)),-1,np.int32)
                for i,(A,B) in enumerate(rows):
                    for j,(C,D) in enumerate(rows):
                        I=tuple(sorted(A+(o,)+D));J=tuple(sorted(B+C+(o2,)));idx[i,j]=R.cls.get((I,J),-1)
                terms.append((g[o,o2],idx))
        out.append((rows,terms))
    return out
def loc_eval(part,y):
    rows,terms=part;yy=np.append(y,0.)
    return sum(c*yy[idx] for c,idx in terms)
