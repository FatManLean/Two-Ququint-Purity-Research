#!/usr/bin/env python3
"""Classification of prime-order Clifford symmetries of a hypothetical two-ququint SIC fiducial.

Weyl operators W_w = w^{3 a.b} X^a Z^b, w = (a,b) in F_5^4, symplectic form [u,v] = a.b' - b.a'.
A SIC fiducial psi has |<psi|W_w|psi>|^2 = 1/26 for all w != 0; then every Lagrangian basis has
sum_x p_x^2 = 1/13, every symplectic-plane reduced state has purity 5/13, and P(psi) = 1/13.

For every conjugacy class of elements S of prime order r in Sp(4,5), every relevant translation a, and every
eigenspace E of C = W_a U_S, this script shows that E contains no SIC fiducial, by one of:
  [G] r = 2: the field argument of Lemma 2 (no computation needed; listed for completeness)
  [T1] E lies in the span of at most 12 states of one stabilizer basis   (then sum p^2 >= 1/12)
  [T2] for some symplectic plane, every state of E has reduced rank <= 2 (then purity >= 1/2)
  [T3] for some w != 0 the numerical radius of Pi_E W_w Pi_E is below 1/sqrt(26)
  [SOS] E is one of the subspaces with a verified certificate P >= 2/25 (verify_sos.py)
Floating-point tests are reported with their margins.
"""
import sys, time, itertools as it
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
t0 = time.time(); p = 5; w5 = np.exp(2j * np.pi / 5)
V = [tuple(v) for v in it.product(range(p), repeat=4)]; idx = {v: i for i, v in enumerate(V)}
def symp(u, v): return (u[0] * v[2] + u[1] * v[3] - u[2] * v[0] - u[3] * v[1]) % p
pts = [(s, t) for s in range(5) for t in range(5)]; pi = {x: i for i, x in enumerate(pts)}

# ---------------- Sp(4,5) and its conjugacy classes (exact) ----------------
Om = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]])
def transv(v, c=1): v = np.array(v); return (np.eye(4, dtype=int) + c * np.outer(v, Om @ v)) % p
gv = ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0])
gens = [transv(v) for v in gv]
pw = (5 ** np.arange(16)).astype(np.int64)
def code(M): return M.reshape(-1, 16).astype(np.int64) @ pw
elems = np.eye(4, dtype=np.int8)[None]; codes = code(elems); front = elems
while len(front):
    new = np.concatenate([(np.einsum('nij,jk->nik', front.astype(np.int16), g) % p).astype(np.int8) for g in gens])
    nc = code(new); nc, ix = np.unique(nc, return_index=True); new = new[ix]
    keep = ~np.isin(nc, codes); front = new[keep]
    codes = np.concatenate([codes, nc[keep]]); elems = np.concatenate([elems, front])
    o = np.argsort(codes); codes = codes[o]; elems = elems[o]
assert len(codes) == 5 ** 4 * 24 * 624
for g in gens: assert np.all((g.T @ Om @ g - Om) % p == 0)
N = len(codes); rows = []; cols = []
for v in gv:
    g = transv(v, 1); gi = transv(v, -1)
    conj = np.einsum('ij,njk,kl->nil', g, elems.astype(np.int16), gi) % p
    j = np.searchsorted(codes, code(conj)); rows.append(np.arange(N)); cols.append(j)
A = coo_matrix((np.ones(5 * N, dtype=np.int8), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
ncls, lab = connected_components(A, directed=True, connection='weak')
del A, rows, cols, conj
def label(S): c = int((np.asarray(S).reshape(16).astype(np.int64) % 5) @ pw); j = np.searchsorted(codes, c); assert codes[j] == c; return int(lab[j])
def order(S):
    M = np.eye(4, dtype=int)
    for k in range(1, 1000):
        M = (M @ S) % p
        if np.all(M == np.eye(4, dtype=int)): return k
sizes = np.bincount(lab)
reps = {}
for c in range(ncls):
    S = elems[np.flatnonzero(lab == c)[0]].astype(int); r = order(S)
    if r in (2, 3, 5, 13): reps[c] = S
print('[1] |Sp(4,5)| = %d, %d conjugacy classes, %d classes of prime order  (%.0fs)' % (N, ncls, len(reps), time.time() - t0), flush=True)

# ---------------- Weyl operators, metaplectic operators ----------------
def weyl(w):
    a = (w[0], w[1]); b = (w[2], w[3]); M = np.zeros((25, 25), complex); ph = w5 ** ((3 * (a[0] * b[0] + a[1] * b[1])) % 5)
    for x in pts: M[pi[((x[0] + a[0]) % 5, (x[1] + a[1]) % 5)], pi[x]] = ph * w5 ** ((b[0] * x[0] + b[1] * x[1]) % 5)
    return M
Wm = {w: weyl(w) for w in V}
def metaplectic(S):
    rng = np.random.default_rng(0); X = rng.normal(size=(25, 25)) + 1j * rng.normal(size=(25, 25)); M = 0
    for w in V: M = M + Wm[tuple((S @ np.array(w)) % p)] @ X @ Wm[w].conj().T
    U = M / np.sqrt(np.trace(M.conj().T @ M).real / 25)
    assert np.allclose(U.conj().T @ U, np.eye(25), atol=1e-9)
    for w in V[1:40]: assert np.allclose(U @ Wm[w] @ U.conj().T, Wm[tuple((S @ np.array(w)) % p)], atol=1e-8)
    return U
def monomial(Amat, q):
    U = np.zeros((25, 25), complex)
    for x in pts: U[pi[tuple((Amat @ np.array(x)) % 5)], pi[x]] = w5 ** (q(x) % 5)
    return U
def sympl_of(U):
    S = np.zeros((4, 4), int)
    for k, e in enumerate(np.eye(4, dtype=int)):
        M = U @ Wm[tuple(e)] @ U.conj().T; hit = [w for w in V if abs(np.trace(Wm[w].conj().T @ M)) > 24]
        assert len(hit) == 1; S[:, k] = hit[0]
    return S
# monomial normal forms used by the certificates
J = np.array([[1, 1], [0, 1]]); Az = np.array([[2, 4], [2, 2]])
NF = {}
for name, Umat in (('c16', monomial(J, lambda x: 2 * x[0] * x[0])), ('c17', monomial(J, lambda x: x[0] * x[0])),
                   ('c31', monomial(Az, lambda x: 0))):
    S = sympl_of(Umat); NF[label(S)] = (name, S, Umat)
print('[2] monomial normal forms: ' + ', '.join('%s is in class %d (order %d)' % (v[0], c, order(v[1])) for c, v in NF.items()), flush=True)

# ---------------- tests ----------------
STAB = []
lag = set()
for u in V[1:]:
    for v in V[1:]:
        if symp(u, v) == 0:
            L = frozenset(tuple((a * np.array(u) + b * np.array(v)) % p) for a in range(p) for b in range(p))
            if len(L) == 25: lag.add(L)
lag = [sorted(L) for L in lag]; assert len(lag) == 156
for L in lag:
    seen = {}
    for x in V:
        key = tuple(symp(x, w) for w in L)
        if key not in seen: seen[key] = x
    basis = []
    for x in seen.values():
        Pj = sum(w5 ** ((-symp(x, w)) % 5) * Wm[w] for w in L) / 25
        e, Ue = np.linalg.eigh((Pj + Pj.conj().T) / 2); basis.append(Ue[:, -1])
    STAB.append(np.array(basis))
planes = []; seenp = set()
for u in V[1:]:
    for v in V[1:]:
        if symp(u, v):
            P = frozenset(tuple((a * np.array(u) + b * np.array(v)) % p) for a in range(p) for b in range(p))
            if P not in seenp: seenp.add(P); planes.append(sorted(P))
assert len(planes) == 650
def U1(i, j):
    M = np.zeros((5, 5), complex); ph = w5 ** ((3 * i * j) % 5)
    for x in range(5): M[(x + i) % 5, x] = ph * w5 ** ((j * x) % 5)
    return M
U1s = {(i, j): U1(i, j) for i in range(5) for j in range(5)}
plane_maps = []
for P in planes:
    u = next(w for w in P if any(w)); v = next(w for w in P if symp(u, w))
    f = tuple(int(t) for t in (pow(int(symp(u, v)), 3, 5) * np.array(v)) % 5)
    plane_maps.append([(idx[tuple(int(t) for t in (i * np.array(u) + j * np.array(f)) % 5)], (i, j)) for i in range(5) for j in range(5)])
s26 = 1 / np.sqrt(26)
def test_T1(B):
    best = 99
    for L, bs in enumerate(STAB):
        nrm = np.linalg.norm(bs.conj() @ B, axis=1); cnt = int(np.sum(nrm > 1e-6))
        gap = nrm[nrm > 1e-6].min() / max(nrm[nrm <= 1e-6].max(initial=0), 1e-300) if cnt else np.inf
        if cnt <= 12 and gap > 1e6: return 'T1 (support %d, gap %.0e)' % (cnt, gap)
    return None
def test_T2(B):
    c = np.array([np.trace(B.conj().T @ Wm[w] @ B) for w in V])
    for pm in plane_maps:
        R = sum(c[i] * U1s[ij].conj().T for i, ij in pm); sv = np.linalg.svd(R, compute_uv=False)
        if sv[2] < 1e-9 * sv[0]: return 'T2 (reduced rank <= 2, sv3/sv1 %.0e)' % (sv[2] / sv[0])
    return None
def numrad_upper(Bm, n=720):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False); best = 0
    for t in th:
        H = (np.exp(1j * t) * Bm + np.exp(-1j * t) * Bm.conj().T) / 2; best = max(best, np.linalg.eigvalsh(H)[-1])
    return best + np.linalg.norm(Bm, 2) * np.pi / n + 1e-12
def test_T3(B):
    for w in V[1:]:
        C = B.conj().T @ Wm[w] @ B
        nr = np.linalg.norm(C, 2) if np.linalg.norm(C, 2) < s26 * 0.999 else numrad_upper(C)
        if nr < s26 - 1e-6: return 'T3 (w=%s, radius %.4f < %.4f)' % (''.join(map(str, w)), nr, s26)
    return None
def eigspaces(U):
    ev, vec = np.linalg.eig(U); out = []; used = np.zeros(25, bool)
    for i in range(25):
        if used[i]: continue
        sel = np.abs(ev - ev[i]) < 1e-6; used |= sel; Bq, _ = np.linalg.qr(vec[:, sel]); out.append(Bq)
    return out
import os
HERE = os.path.dirname(os.path.abspath(__file__))
def cert_basis(fname, conj=False):
    z = np.load(os.path.join(HERE, 'certificates', fname), allow_pickle=False); off = z['coord_off']; B = np.zeros((25, len(off) - 1), complex)
    for j in range(len(off) - 1):
        for x, e in zip(z['coord_x'][off[j]:off[j + 1]], z['coord_e'][off[j]:off[j + 1]]): B[x, j] = np.exp(2j * np.pi * e / 15)
    B /= np.linalg.norm(B, axis=0)
    return B.conj() if conj else B
certified = {}
for nm, mlist in (('c16', (0, 2, 3)), ('c17', (0, 1, 4)), ('c31', (0, 1))):
    for m in mlist: certified[(nm, m)] = cert_basis('%s_%d.npz' % (nm, m))
certified[('c31', 2)] = cert_basis('c31_1.npz', conj=True)     # complex conjugate subspace, same P values

# ---------------- run over classes ----------------
summary = []
for c, S in sorted(reps.items(), key=lambda kv: (order(kv[1]), kv[0])):
    r = order(S)
    if c in NF: nm, S, US = NF[c]
    else: nm = None; US = metaplectic(S)
    if r == 5:
        Cen = []
        for st in range(0, len(elems), 500000):
            ch = elems[st:st + 500000].astype(np.int16)
            ok = np.all(((np.einsum('nij,jk->nik', ch, S) - np.einsum('ij,njk->nik', S, ch)) % p).reshape(len(ch), -1) == 0, axis=1)
            Cen.append(ch[ok].astype(int))
        Cen = np.concatenate(Cen)
        imgs = {tuple(((S - np.eye(4, dtype=int)) @ np.array(t)) % p) for t in V}
        canon = lambda a: min(tuple((np.array(a) + np.array(m)) % p) for m in imgs)
        orb = {}; trans = []
        for a in sorted({canon(a) for a in V}):
            if a in orb: continue
            for g in Cen: orb[canon(tuple((g @ np.array(a)) % p))] = a
            trans.append(a)
    else: trans = [(0, 0, 0, 0)]
    for a in trans:
        U = (Wm[a] @ US) if any(a) else US
        for B in eigspaces(U):
            if r == 2: why = 'G (Lemma 2)'
            else:
                why = test_T1(B) or test_T2(B) or test_T3(B)
                if why is None and nm is not None and not any(a):
                    lam = np.vdot(B[:, 0], U @ B[:, 0]); m = None
                    if nm == 'c31': m = int(round(np.angle(lam) / (2 * np.pi / 3))) % 3
                    else: m = int(round(np.angle(lam) / (2 * np.pi / 5))) % 5
                    if (nm, m) in certified:
                        Bc = certified[(nm, m)]; same = Bc.shape[1] == B.shape[1] and np.allclose(Bc @ Bc.conj().T, B @ B.conj().T, atol=1e-9)
                        if same: why = 'SOS (certificate %s_%d%s)' % (nm, m, ', complex conjugate of c31_1' if (nm, m) == ('c31', 2) else '')
            summary.append((r, c, a, B.shape[1], why))
            print('  order %2d class %2d translation %s dim %2d : %s' % (r, c, ''.join(map(str, a)), B.shape[1], why or 'NOT EXCLUDED'), flush=True)
bad = [s for s in summary if s[4] is None]
print('[3] %d eigenspaces examined, %d not excluded  (%.0fs)' % (len(summary), len(bad), time.time() - t0))
print('VERIFIED (given Lemma 2 and the SOS certificates)' if not bad else 'NOT COMPLETE')
