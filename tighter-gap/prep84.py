# Modified from independent_prep.py (Apache 2.0, FatManLean): cutoff raised from 2/25 to 21/250 and supports 7 and up included. Writes data84.txt.
# Independent data preparation (own conventions): canonical row = lexicographic MAX over row-affine
# adjustments; translation representative = lexicographic MIN canonical translate; labels = sorted signatures.
import itertools as it, numpy as np
from math import factorial
from collections import Counter
def sig(r):
    n = sum(v >= 0 for v in r); H = []
    for i, j in ((1,1), (1,2), (2,2)):
        h = [0]*5
        for x in range(5):
            a, b, c, d = r[x], r[(x+i) % 5], r[(x+j) % 5], r[(x+i+j) % 5]
            if min(a, b, c, d) >= 0: h[(a + d - b - c) % 5] += 1
        H += h
    return (n, *H, *[sum(r[x] >= 0 and r[(x+s) % 5] >= 0 for x in range(5)) for s in (1, 2)])
def affine(r, m, b): return tuple(-1 if v < 0 else (v + m*i + b) % 5 for i, v in enumerate(r))
def canon(r): return max(affine(r, a, b) for a in range(5) for b in range(5))
def shift(r, s): return tuple(r[(i + s) % 5] for i in range(5))
raw = list(it.product(range(-1, 5), repeat=5))
cls = {}
for r in raw: cls.setdefault(sig(r), set()).add(canon(r))
labels = sorted(cls); lab = {s: i for i, s in enumerate(labels)}
crow = sorted(set().union(*cls.values())); cidx = {r: i for i, r in enumerate(crow)}
assert len(labels) == 55
# every raw row = some canonical row + affine term, and canonical forms are unique per affine class
assert all(any(affine(canon(r), m, b) == r for m in range(5) for b in range(5)) for r in raw)
prof = []
for s in labels:
    rows = sorted(cls[s]); sizes = {len({canon(shift(r, t)) for t in range(5)}) for r in rows}
    assert len(sizes) == 1
    moving = sizes.pop() == 5
    limited = [r for r in rows if r == min(canon(shift(r, t)) for t in range(5))]
    assert len(limited) * (5 if moving else 1) == len(rows)
    prof.append((s, [cidx[r] for r in rows], moving, [cidx[r] for r in limited]))
# profile maps (x -> a x, conjugation, + q x^2), row relabelings, eligibility, least representatives
maps = []
for a, q, e in it.product(range(1, 5), range(5), (1, -1)):
    m = []
    for s in labels:
        img = {sig(tuple(-1 if r[(a*x) % 5] < 0 else (e*r[(a*x) % 5] + q*x*x) % 5 for x in range(5))) for r in cls[s]}
        assert len(img) == 1; m.append(lab[img.pop()])
    maps.append(m)
maps = np.array(maps); S = np.array(labels, dtype=np.int64); pw = 55**np.arange(4, -1, -1, dtype=np.int64)
least, ordered = [], 0
src = it.combinations_with_replacement(range(55), 5)
while chunk := list(it.islice(src, 400000)):
    g = np.array(chunk, dtype=np.int64); s = S[g].sum(axis=1)
    k = s[:, 0]; d = k*(k-1); h = s[:, 1:16].reshape(-1, 3, 5)
    nj = [(h*np.roll(h, -j, axis=2)).sum(axis=2) for j in range(3)]; w = np.array([36000, 72000, 36000])
    A = 3000*k*k + 250*d*d - 252*k**4 + 125*((24*s[:, 16:] - d[:, None])**2).sum(axis=1) + ((2*nj[0]-nj[1]-nj[2])*w).sum(axis=1)
    B = ((nj[1]-nj[2])*w).sum(axis=1)
    pos = ((A >= 0) & (B >= 0) & ((A > 0) | (B > 0))) | ((A > 0) & (B < 0) & (A*A > 5*B*B)) | ((A < 0) & (B > 0) & (5*B*B > A*A))
    gk = g[(k >= 7) & ~pos]
    ordered += sum(120 // np.prod([factorial(c) for c in Counter(r.tolist()).values()]) for r in gk)
    least += [tuple(x) for x in gk[(gk @ pw) <= (np.sort(maps[:, gk], axis=2) @ pw).min(axis=0)]]
Ym = [[(a*i + b) % 5 for i in range(5)] for a in range(1, 5) for b in range(5)]
jobs = sorted({p for g in least for p in set(it.permutations(g)) if all(tuple(p[i] for i in m) >= p for m in Ym)})
print('canonical rows', len(crow), ' eligible ordered', ordered, ' jobs', len(jobs))
with open('data84.txt', 'w') as f:
    print(len(crow), file=f)
    for r in crow: print(*r, file=f)
    for s, rows, moving, limited in prof:
        print(*s, int(moving), len(rows), *rows, len(limited), *limited, file=f)
    print(len(jobs), file=f)
    for p in jobs: print(*p, file=f)
