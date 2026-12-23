#!/usr/bin/env python3
"""Exact verifier for the twisted-family certificates in certificates/.

Each certificate concerns a cubic form f(s,t) = c0 s^3 + c1 s^2 t + c2 s t^2 + c3 t^3 over F_5
and a level lam >= 49/625, and claims that for every g in C^5 the two-ququint vector

    z(s,t) = w^{f(s,t)} g(t),   w = exp(2 pi i/5),

satisfies P(z) >= lam * N(z)^4, where N(z) = sum |z|^2 and
P(z) = sum_{u,v in F_5^2} |sum_x z_x z_{x+u+v} conj(z_{x+u}) conj(z_{x+v})|^2,
which equals (1/25) sum_W |<z|W|z>|^4 over the 625 two-ququint Weyl operators.

For each certificate the verifier checks, in exact arithmetic over Q(w), the identity

    10 (P - lam N^4) = sum_{tau in G} s(tau g),
    s(g) = sum_b m_b(g)^* V_b S_b V_b^* m_b(g),

where G is the 10 maps g(t) -> g(t+a), g(t) -> conj(g(a-t)), and that every S_b is
positive definite. Then s >= 0 everywhere, so P - lam N^4 >= 0.

It then checks that the certified cubics meet every orbit of (c0,c1,c2) in F_5^3 under the
substitutions (s,t) -> (l s + k t, m t) (l, m nonzero) and f -> -f. Family.md explains why this
covers every cubic polynomial and every direction.

The field Q(w) is implemented here from scratch as Q[C_5] modulo (1,1,1,1,1). The proof uses only
the Python standard library; NumPy is used for floating-point cross-checks that the proof does not use.
"""
import sys, os, glob, json, gzip, time, cmath, random, itertools as it
from fractions import Fraction as Fr
from collections import defaultdict
from math import factorial, comb

t0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
W = cmath.exp(2j * cmath.pi / 5)
LAM0 = Fr(49, 625)


# ---------------- Q(w) = Q[C_5] / (1+w+w^2+w^3+w^4) ----------------
class K:
    """Element of Q(w) as a 5-vector of coefficients of w^0..w^4, normalized to sum 0."""
    __slots__ = ('v',)

    def __init__(self, v, normalized=False):
        if normalized:
            self.v = v
        else:
            v = [Fr(x) for x in v]
            m = sum(v, Fr(0)) / 5
            self.v = tuple(x - m for x in v)

    @staticmethod
    def basis(a):                      # a0 + a1 w + a2 w^2 + a3 w^3
        return K([Fr(a[0]), Fr(a[1]), Fr(a[2]), Fr(a[3]), Fr(0)])

    @staticmethod
    def wp(k, c=1):                    # c * w^k
        v = [0] * 5
        v[k % 5] = c
        return K(v)

    def __add__(self, o):
        return K(tuple(a + b for a, b in zip(self.v, o.v)), True)

    def __sub__(self, o):
        return K(tuple(a - b for a, b in zip(self.v, o.v)), True)

    def __mul__(self, o):
        if not isinstance(o, K):
            o = Fr(o)
            return K(tuple(a * o for a in self.v), True)
        r = [Fr(0)] * 5
        for i, a in enumerate(self.v):
            if a:
                for j, b in enumerate(o.v):
                    if b:
                        r[(i + j) % 5] += a * b
        return K(r)

    def conj(self):
        v = self.v
        return K((v[0], v[4], v[3], v[2], v[1]), True)

    def iszero(self):
        return not any(self.v)

    def __eq__(self, o):
        return self.v == o.v

    def __complex__(self):
        return sum(float(a) * W ** k for k, a in enumerate(self.v))


ZERO = K([0] * 5)
SQRT5 = K([0, 1, -1, -1, 1])           # Gauss sum w - w^2 - w^3 + w^4 = +sqrt(5)


def real_parts(x):
    """x real -> (p, q) with x = p + q sqrt5, exactly."""
    v = x.v
    assert v[1] == v[4] and v[2] == v[3], 'element is not real'
    p = v[0] - (v[1] + v[2]) / 2
    q = (v[1] - v[2]) / 2
    assert K.wp(0, p) + SQRT5 * q == x
    return p, q


def sign(x):
    p, q = real_parts(x)
    sp, sq = (p > 0) - (p < 0), (q > 0) - (q < 0)
    if sq == 0:
        return sp
    if sp == 0 or sp == sq:
        return sq if sp == 0 else sp
    c = p * p - 5 * q * q
    return sp if c > 0 else (sq if c < 0 else 0)


def inv_real(x):
    p, q = real_parts(x)
    n = p * p - 5 * q * q
    return (K.wp(0, p) - SQRT5 * q) * (Fr(1) / n)


def positive_definite(M):
    """Exact LDL^*: True iff the Hermitian matrix M over Q(w) is positive definite."""
    n = len(M)
    for i in range(n):
        for j in range(n):
            if not M[i][j] == M[j][i].conj():
                return False
    A = [row[:] for row in M]
    for k in range(n):
        if sign(A[k][k]) <= 0:
            return False
        di = inv_real(A[k][k])
        for i in range(k + 1, n):
            if A[i][k].iszero():
                continue
            l = A[i][k] * di
            for j in range(k + 1, n):
                if not A[k][j].iszero():
                    A[i][j] = A[i][j] - l * A[k][j]
    return True


random.seed(5)
for _ in range(300):
    a = K([Fr(random.randint(-9, 9), random.randint(1, 7)) for _ in range(5)])
    b = K([Fr(random.randint(-9, 9), random.randint(1, 7)) for _ in range(5)])
    assert abs(complex(a * b) - complex(a) * complex(b)) < 1e-9
    assert abs(complex(a + b) - complex(a) - complex(b)) < 1e-9
    assert abs(complex(a.conj()) - complex(a).conjugate()) < 1e-9
    r = a + a.conj()
    x = complex(r).real
    if abs(x) > 1e-9:
        assert sign(r) == (1 if x > 0 else -1)
        assert abs(complex(inv_real(r)) * x - 1) < 1e-9
assert SQRT5 * SQRT5 == K.wp(0, 5) and abs(complex(SQRT5) - 5 ** 0.5) < 1e-12
print('[1] Q(w) arithmetic self-tests passed')

import numpy as np                      # floating-point cross-checks only
rng = np.random.default_rng(7)
pts = [(s, t) for s in range(5) for t in range(5)]


def weyl_purity(psi):                   # (1/25) sum_{a,b in F_5^2} |<psi|X^a Z^b|psi>|^4
    z = psi.reshape(5, 5)
    tot = 0.0
    for a in pts:
        c = np.conj(z) * np.roll(np.roll(z, a[0], 0), a[1], 1)
        tot += np.sum(np.abs(np.fft.fft2(c)) ** 4)
    return tot / 25


def eval_poly(poly, g):
    tot = 0
    for (I, J), val in poly.items():
        tot += complex(val) * np.prod([g[i] for i in I]) * np.prod([np.conj(g[j]) for j in J])
    return tot


def multinom(I):
    r = factorial(len(I))
    for k in set(I):
        r //= factorial(I.count(k))
    return r


def check(path):
    cert = json.loads(gzip.open(path, 'rt').read())
    f = cert['cubic']
    lam = Fr(cert['lam'])
    name = os.path.basename(path)
    fails = []
    if lam < LAM0:
        fails.append('level below 49/625')

    def fval(s, t):
        return (f[0] * s ** 3 + f[1] * s * s * t + f[2] * s * t * t + f[3] * t ** 3) % 5

    # exact coefficients of P - lam N^4 on the family
    add = lambda a, b: ((a[0] + b[0]) % 5, (a[1] + b[1]) % 5)
    P = defaultdict(lambda: [0] * 5)
    for u in pts:
        for v in pts:
            R = defaultdict(lambda: [0] * 5)
            for x in pts:
                a, b, c, d = x, add(add(x, u), v), add(x, u), add(x, v)
                e = (fval(*a) + fval(*b) - fval(*c) - fval(*d)) % 5
                R[(tuple(sorted((a[1], b[1]))), tuple(sorted((c[1], d[1]))))][e] += 1
            for (I1, J1), x1 in R.items():
                for (I2, J2), x2 in R.items():
                    acc = P[(tuple(sorted(I1 + J2)), tuple(sorted(J1 + I2)))]
                    for i in range(5):
                        if x1[i]:
                            for j in range(5):
                                if x2[j]:
                                    acc[(i - j) % 5] += x1[i] * x2[j]
    target = {key: K(cnt) for key, cnt in P.items()}
    for I in it.combinations_with_replacement(range(5), 4):      # N = 5 sum |g|^2
        target[(I, I)] = target.get((I, I), ZERO) - K.wp(0, lam * 625 * multinom(I))
    for _ in range(2):                                            # float check of the polynomial
        g = rng.normal(size=5) + 1j * rng.normal(size=5)
        z = np.array([W ** fval(s, t) * g[t] for (s, t) in pts])
        N = np.sum(np.abs(z) ** 2)
        val = eval_poly(target, g)
        if not (abs(val.imag) < 1e-8 * N ** 4 and abs(val.real - (weyl_purity(z) - float(lam) * N ** 4)) < 1e-8 * N ** 4):
            fails.append('polynomial does not match the Weyl-operator purity')
    # equality at the unit vectors g(t) = w^{d t^3 + a t + b t^2}/5
    eq = []
    for d in range(5):
        for a in range(5):
            for b in range(5):
                e = [(d * t ** 3 + a * t + b * t * t) % 5 for t in range(5)]
                tot = ZERO
                for (I, J), cnt in P.items():
                    tot = tot + K(cnt) * K.wp(sum(e[i] for i in I) - sum(e[j] for j in J))
                if tot == K.wp(0, lam * 5 ** 8):
                    eq.append(d)
    # the sum of squares
    s_poly = defaultdict(lambda: ZERO)
    pd_ok = 0
    for b in cert['blocks']:
        rows = [(tuple(A), tuple(B)) for A, B in b['rows']]
        ok_rows = all(len(A) + len(B) == 4 and all(0 <= x < 5 for x in A + B) for A, B in rows)
        V = [[K.basis(e) for e in vec] for vec in b['V']]
        S = [[K.basis(e) for e in row] for row in b['S']]
        k, m = len(rows), len(V)
        if not (ok_rows and all(len(vec) == k for vec in V) and len(S) == m and all(len(r) == m for r in S)):
            fails.append('malformed block')
            continue
        if positive_definite(S):
            pd_ok += 1
        VS = [[sum((V[a][i] * S[a][c] for a in range(m) if not V[a][i].iszero()), ZERO)
               for c in range(m)] for i in range(k)]
        for i in range(k):
            for j in range(k):
                q = sum((VS[i][c] * V[c][j].conj() for c in range(m) if not V[c][j].iszero()), ZERO)
                if q.iszero():
                    continue
                (Ai, Bi), (Aj, Bj) = rows[i], rows[j]
                key = (tuple(sorted(Bi + Aj)), tuple(sorted(Ai + Bj)))   # conj(m_i) Q_ij m_j
                s_poly[key] = s_poly[key] + q
    if pd_ok != len(cert['blocks']):
        fails.append('a Gram matrix is not positive definite')
    avg = defaultdict(lambda: ZERO)
    for a in range(5):
        for (I, J), val in s_poly.items():
            key = (tuple(sorted((x + a) % 5 for x in I)), tuple(sorted((x + a) % 5 for x in J)))
            avg[key] = avg[key] + val                                 # g(t) -> g(t+a)
            key = (tuple(sorted((a - x) % 5 for x in J)), tuple(sorted((a - x) % 5 for x in I)))
            avg[key] = avg[key] + val                                 # g(t) -> conj(g(a-t))
    keys = set(avg) | set(target)
    bad = sum(1 for key in keys if not avg.get(key, ZERO) * Fr(1, 10) == target.get(key, ZERO))
    if bad:
        fails.append('identity fails on %d monomials' % bad)
    rays = {d: eq.count(d) for d in sorted(set(eq))}
    print('[2] %-20s cubic %s  level %-7s  blocks %2d  positive definite %2d  identity mismatches %d  '
          'rays with P = level: %d %s  %s  (%.0fs)'
          % (name, f, lam, len(cert['blocks']), pd_ok, bad, len(eq),
             ('(cubic parts ' + ', '.join('(%d,%d,%d,%d) x%d' % (f[0], f[1], f[2], (f[3] + d) % 5, n)
                                         for d, n in rays.items()) + ')') if eq else '',
             'OK' if not fails else 'FAILED: ' + '; '.join(fails), time.time() - t0), flush=True)
    return dict(cubic=tuple(f), lam=lam, ok=not fails)


paths = sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, 'certificates', 'twist_*.json.gz')))
results = [check(p) for p in paths]


# ---------------- coverage of all cubic forms ----------------
def subst(F, l, k, m):
    """coefficients (s^3, s^2 t, s t^2, t^3) of F(l s + k t, m t)."""
    out = [0, 0, 0, 0]
    for i in range(4):                  # term F[3-i] s^i t^(3-i)
        for r in range(i + 1):
            out[3 - r] += F[3 - i] * comb(i, r) * l ** r * k ** (i - r) * m ** (3 - i)
    return tuple(x % 5 for x in out)


orbit_of = {}
reps = []
for F in it.product(range(5), repeat=3):
    if F in orbit_of:
        continue
    orb = {F}
    todo = [F]
    while todo:
        G = todo.pop()
        imgs = [tuple((-x) % 5 for x in G)]
        imgs += [subst(G + (0,), l, k, m)[:3] for l in range(1, 5) for k in range(5) for m in range(1, 5)]
        for H in imgs:
            if H not in orb:
                orb.add(H)
                todo.append(H)
    for H in orb:
        orbit_of[H] = len(reps)
    reps.append(sorted(orb))
best = {}
for r in results:
    if r['ok']:
        o = orbit_of[r['cubic'][:3]]
        best[o] = max(best.get(o, LAM0), r['lam'])
print('[3] the 125 forms (c0,c1,c2) fall into %d orbits:' % len(reps))
for o, orb in enumerate(reps):
    print('      orbit of %s, %3d forms: %s' % (orb[0] if orb[0] != (0, 0, 0) else (0, 0, 0), len(orb),
          ('certified, P >= %s' % best[o]) if o in best else 'NOT CERTIFIED'))
covered = len(best) == len(reps)
allok = all(r['ok'] for r in results)

if allok and covered:
    print('VERIFIED: P >= 49/625 on every family w^{f(s,t)} g(t) with f a cubic form over F_5; '
          'all %d certificates exact and positive definite, all %d orbits covered.  (%.0fs)'
          % (len(results), len(reps), time.time() - t0))
else:
    print('REJECTED:', 'some certificate failed' if not allok else '', '' if covered else 'some orbit not covered')
    sys.exit(1)
