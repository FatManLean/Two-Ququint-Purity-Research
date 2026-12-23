"""Independent check of the far-region certificate for the S3-fixed subspace of two ququints.

Usage: python3 verify_s3.py certificate_s3_far.npz

Claim checked: let V be the 7-dimensional subspace of C^25 fixed by x -> zeta x (zeta of order 3 in F_25^*)
and x -> x^5 (Frobenius). Let z_g (four given vectors) and H = <mu-permutation, w^N(x) phase, conjugation>.
For every unit z in V with |<h z_g, z>|^2 <= c_r for all h in H and all four g, the stabilizer purity is
P(z) >= lam_t - (residual bound) > 49/625.
Each z_g is checked, in 40-digit arithmetic, to be within eps of an exact Clifford image of the cubic
state w^{Tr x^3}/5, with sqrt(c_r) - eps >= cos(1/21).
"""
import sys, math, time, itertools as it
from fractions import Fraction
from collections import defaultdict
import numpy as np
import mpmath as mp

t0 = time.time()
C = np.load(sys.argv[1] if len(sys.argv) > 1 else 'certificate_s3_far.npz')
lam_t = Fraction(int(C['lam_num']), int(C['lam_den']))
cr = float(C['cr'])
U = 2.0 ** -53

# ---------- F_25 = F_5[s]/(s^2 - 2), point (x, y) <-> x + y s, index 5x + y ----------
pts = [(x, y) for x in range(5) for y in range(5)]
idx = {q: i for i, q in enumerate(pts)}
def mul(a, b): return ((a[0]*b[0] + 2*a[1]*b[1]) % 5, (a[0]*b[1] + a[1]*b[0]) % 5)
def add(a, b): return ((a[0]+b[0]) % 5, (a[1]+b[1]) % 5)
def pw(a, n):
    r = (1, 0)
    for _ in range(n): r = mul(r, a)
    return r
def tr(a): return (2*a[0]) % 5
def frob(a): return (a[0], (-a[1]) % 5)
def norm(a): return mul(a, frob(a))[0]
assert all(mul(q, frob(q))[1] == 0 for q in pts)
assert pw((0, 1), 2) == (2, 0) and all(pw(q, 24) == (1, 0) for q in pts if q != (0, 0))
zeta = next(a for a in pts if a != (1, 0) and pw(a, 3) == (1, 0))
mu = next(a for a in pts if pw(a, 12) == (1, 0) and pw(a, 4) != (1, 0) and pw(a, 6) != (1, 0))

# ---------- orbits of <zeta, Frobenius>, compare with the certificate ----------
seen = {}
orbs = []
for q in pts:
    if q in seen: continue
    o = {q}; fr = [q]
    while fr:
        nf = []
        for a in fr:
            for b in (mul(zeta, a), frob(a)):
                if b not in o: o.add(b); nf.append(b)
        fr = nf
    for a in o: seen[a] = len(orbs)
    orbs.append(sorted(idx[a] for a in o))
cert_orbs = [[i for i in row if i >= 0] for row in C['orbits']]
assert sorted(map(tuple, orbs)) == sorted(map(tuple, cert_orbs)), 'orbit partition differs'
orbs = cert_orbs                                    # use the certificate's numbering
m = len(orbs)
of = np.zeros(25, int)
for k, o in enumerate(orbs): of[o] = k
size = np.array([len(o) for o in orbs])
wt = [norm(pts[o[0]]) for o in orbs]
assert all(len({norm(pts[i]) for i in o}) == 1 for o in orbs)
mperm = [of[idx[mul(mu, pts[o[0]])]] for o in orbs]
assert all(len({of[idx[mul(mu, pts[i])]] for i in o}) == 1 for o in orbs)
print('subspace dimension', m, 'orbit sizes', list(size), '%.0fs' % (time.time() - t0), flush=True)

# ---------- classes of balanced pairs (A, B), |A| = |B| = 4 ----------
def cwr(n, k): return list(it.combinations_with_replacement(range(n), k))
def W(A): return sum(wt[a] for a in A) % 5
G = [list(range(m))]
while True:
    new = [[g[h] for h in mperm] for g in G]
    new = [g for g in new if g not in G]
    if not new: break
    G += new
M4 = cwr(m, 4)
cls = {}
reps = []
for A in M4:
    for B in M4:
        if W(A) != W(B) or (A, B) in cls: continue
        c = len(reps); reps.append((A, B))
        for g in G:
            gA = tuple(sorted(g[a] for a in A)); gB = tuple(sorted(g[b] for b in B))
            cls[(gA, gB)] = c; cls[(gB, gA)] = c
nc = len(reps)
print('classes', nc, 'symmetry group order on orbits', len(G), '%.0fs' % (time.time() - t0), flush=True)

# ---------- objective row (exact integers) ----------
def a5(i, j): return idx[add(pts[i], pts[j])]
pr = defaultdict(int)
for u in range(25):
    for v in range(25):
        Rt = defaultdict(int)
        for x in range(25):
            Rt[(tuple(sorted((of[x], of[a5(x, a5(u, v))]))), tuple(sorted((of[a5(x, u)], of[a5(x, v)]))))] += 1
        for (a, b), ca in Rt.items():
            for (cc, d), cd in Rt.items():
                I = tuple(sorted(a + d)); J = tuple(sorted(b + cc))
                if W(I) == W(J): pr[cls[(I, J)]] += ca * cd
pr = [pr[c] for c in range(nc)]
def mono(A):
    r = math.factorial(len(A))
    for k in set(A): r //= math.factorial(A.count(k))
    return r
nrow = [0] * nc
for A in M4: nrow[cls[(A, A)]] += mono(A) * math.prod(int(size[a]) for a in A)
print('rows built %.0fs' % (time.time() - t0), flush=True)

# ---------- sanity: rows reproduce purity and N^4 on random states ----------
def weyl_purity(z):
    Z = z.reshape(5, 5); s = 0
    for a in range(5):
        for b in range(5): s += (abs(np.fft.fft2(Z.conj() * np.roll(Z, (-a, -b), (0, 1))))**4).sum()
    return s / 25 / np.vdot(z, z).real**4
def class_moments(w):
    y = np.zeros(nc); cnt = np.zeros(nc)
    for (A, B), c in cls.items():
        y[c] += (np.prod(w[list(A)]) * np.prod(np.conj(w[list(B)]))).real; cnt[c] += 1
    return y / cnt
rng = np.random.default_rng(1)
for _ in range(3):
    w = rng.normal(size=m) + 1j * rng.normal(size=m); w /= math.sqrt(np.sum(size * abs(w)**2))
    yz = class_moments(w)
    p1 = weyl_purity(w[of]); p2 = float(np.dot(pr, yz)); n2 = float(np.dot(nrow, yz))
    print('  random state: Weyl purity %.15f  row %.15f  N^4 row %.15f' % (p1, p2, n2))
    assert abs(p1 - p2) < 1e-12 and abs(n2 - 1) < 1e-12

# ---------- main blocks: class sums of Q entries, exact rounding with fsum ----------
terms = defaultdict(list)
blocks = []
for l in (2, 3, 4):
    ML = cwr(m, l); MR = cwr(m, 4 - l)
    for k in range(5):
        rows = [(A, B) for A in ML for B in MR if (W(A) - W(B)) % 5 == k]
        if not rows: continue
        Q = C['Q_%d_%d' % (l, k)]
        assert Q.shape == (len(rows), len(rows)) and np.array_equal(Q, Q.T)
        ix = np.array([[cls[(tuple(sorted(A + D)), tuple(sorted(B + Cc)))] for (Cc, D) in rows] for (A, B) in rows])
        blocks.append((l, k, Q))
        for c, q in zip(ix.ravel(), Q.ravel()): terms[int(c)].append(float(q))
S1 = [math.fsum(terms[c]) for c in range(nc)]
S1err = [U * abs(s) for s in S1]
print('main blocks', len(blocks), '%.0fs' % (time.time() - t0), flush=True)

# ---------- localizing cut terms ----------
reps_w = C['reps_w']; cut_rep = C['cut_rep']
rows2 = [(A, B) for A in cwr(m, 2) for B in cwr(m, 1)]
acut = np.zeros(nc); acut_abs = np.zeros(nc)
cutZ = []
for i, g in enumerate(cut_rep):
    Wc = C['W_%d' % i]; Z = C['Z_%d' % i]; cutZ.append(Z)
    assert np.allclose(Z, Z.conj().T, rtol=0, atol=0)
    w1 = reps_w[g]
    gm = cr * np.diag(size.astype(float)).astype(complex) - np.outer(size * np.conj(w1), size * w1)
    gabs = cr * np.diag(size.astype(float)) + np.outer(size * abs(w1), size * abs(w1))
    Rm = Wc @ Z @ Wc.conj().T
    Rabs = abs(Wc) @ abs(Z) @ abs(Wc).T
    byc = defaultdict(list); byabs = defaultdict(float)
    for i1, (A1, B1) in enumerate(rows2):
        for j1, (A2, B2) in enumerate(rows2):
            rji = Rm[j1, i1]; rabs = Rabs[j1, i1]
            for o in range(m):
                for o2 in range(m):
                    I = tuple(sorted(A1 + (o,) + B2)); J = tuple(sorted(B1 + A2 + (o2,)))
                    if W(I) != W(J): continue
                    c = cls[(I, J)]
                    byc[c].append((gm[o, o2] * rji).real)
                    byabs[c] += gabs[o, o2] * rabs
    for c, v in byc.items():
        s = math.fsum(v); acut[c] += s; acut_abs[c] += byabs[c]
    print('  cut %d (representative %d, %d directions) done %.0fs' % (i, g, Wc.shape[1], time.time() - t0), flush=True)
# absolute error of each computed cut class sum: products and R = W Z W^* each carry a few roundings
acut_err = 64 * U * acut_abs + 4 * U * abs(acut)

# ---------- positivity ----------
def certify_pd(M):
    n = len(M); d = np.diag(M).copy()
    if not (d > 0).all(): return False, 'nonpositive diagonal'
    sc = 2.0 ** (-np.round(np.log2(d) / 2)); A = M * sc[:, None] * sc[None, :]
    g = (n + 1) * U / (1 - (n + 1) * U); mu_ = 8 * g * n
    A[np.arange(n), np.arange(n)] -= mu_
    try: Lc = np.linalg.cholesky(A)
    except np.linalg.LinAlgError: return False, 'Cholesky failed'
    R2 = math.fsum((Lc ** 2).ravel().tolist()) * (1 + 1e-6)
    err = U * float(np.abs(np.diag(M) * sc * sc - mu_).max()) + g * R2
    return mu_ > err, 'mu %.2e bound %.2e' % (mu_, err)
okQ = True
for l, k, Q in blocks:
    r, msg = certify_pd(Q); okQ &= r
print('all %d Gram blocks positive definite: %s' % (len(blocks), okQ))
okZ = True
for Z in cutZ:
    E = np.block([[Z.real, -Z.imag], [Z.imag, Z.real]]); r, msg = certify_pd(E); okZ &= r
print('all %d cut multipliers positive definite: %s' % (len(cutZ), okZ))

# ---------- residual and final bound ----------
b = np.zeros(nc)
for c, (A, B) in enumerate(reps):
    e = np.bincount(list(A) + list(B), minlength=m)
    b[c] = math.prod((e[o] / (8 * size[o])) ** (e[o] / 2) for o in range(m) if e[o]) * (1 + 1e-12)
tot = Fraction(0)
for c in range(nc):
    r = Fraction(pr[c]) - lam_t * nrow[c] - Fraction(S1[c]) - Fraction(float(acut[c]))
    tot += (abs(r) + Fraction(S1err[c]) + Fraction(float(acut_err[c]))) * Fraction(float(b[c]))
bound = lam_t - tot
print('lam_t = %s;  residual term <= %.3e;  bound on the far region: P >= %.12f   (49/625 = 0.0784)' % (lam_t, float(tot), float(bound)))

# ---------- the four centres are Clifford images of the cubic state ----------
mp.mp.dps = 40
w5 = mp.exp(2j * mp.pi / 5)
z1 = [w5 ** tr(pw(q, 3)) / 5 for q in pts]
Jm = [[w5 ** tr(mul(a, b)) / 5 for b in pts] for a in pts]
def apply(word, z):
    for ch in word:
        if ch == 'J': z = [mp.fsum(Jm[i][j] * z[j] for j in range(25)) for i in range(25)]
        elif ch == 'M':
            nz = [0] * 25
            for i in range(25): nz[idx[mul(mu, pts[i])]] = z[i]
            z = nz
        elif ch == 'N': z = [w5 ** norm(pts[i]) * z[i] for i in range(25)]
        elif ch == 'C': z = [mp.conj(v) for v in z]
        else: raise ValueError(ch)
    return z
okc = True
cos_r = mp.cos(mp.mpf(1) / 21)
for g, word in enumerate(C['rep_words']):
    ze = apply(str(word), z1)
    nrm = mp.sqrt(mp.fsum(abs(v) ** 2 for v in ze))
    zt = [mp.mpc(complex(reps_w[g][of[i]])) for i in range(25)]
    ip = abs(mp.fsum(mp.conj(zt[i]) * ze[i] for i in range(25))) / nrm
    eps = mp.sqrt(max(mp.fsum(abs(v) ** 2 for v in zt) + 1 - 2 * ip, 0))
    inV = all(abs(ze[i] - ze[o[0]]) < mp.mpf(10) ** -30 for o in orbs for i in o)
    good = inV and (mp.sqrt(cr) - eps >= cos_r)
    okc &= good
    print('  centre %d = %s(cubic): in V %s, distance to certificate vector %.2e, sqrt(c_r) - eps - cos(1/21) = %.3e' % (g, word or 'identity', inV, float(eps), float(mp.sqrt(cr) - eps - cos_r)))
ok = okQ and okZ and okc and bound > Fraction(49, 625)
print('CERTIFICATE VALID: P > 49/625 on the far region' if ok else 'FAILED', '%.0fs' % (time.time() - t0))
