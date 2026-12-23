#!/usr/bin/env python3
"""Exact verifier for the twisted-family certificate (certificate_twist.json.gz).

Claim checked: for every g in C^5, the two-ququint vector

    z(s,t) = w^{f(s,t)} g(t),   f(s,t) = s^3 + s t^2 + t^3,   w = exp(2 pi i/5),

satisfies P(z) >= (49/625) N(z)^4, where N(z) = sum |z|^2 and
P(z) = sum_{u,v in F_5^2} |sum_x z_x z_{x+u+v} conj(z_{x+u}) conj(z_{x+v})|^2,
which equals (1/25) sum_W |<z|W|z>|^4 over the 625 two-ququint Weyl operators.

Method: an exact identity in Q(w)[g, conj g]

    10 (P - (49/625) N^4) = sum_{tau in G} s(tau g),
    s(g) = sum_b m_b(g)^* V_b S_b V_b^* m_b(g),

where G is the 10 maps g(t) -> g(t+a), g(t) -> conj(g(a-t)), and every S_b is
positive definite. Then s >= 0 everywhere, so P - (49/625) N^4 >= 0.

Everything is exact. The field Q(w) is implemented here from scratch as
Q[C_5] modulo (1,1,1,1,1); this file uses only the Python standard library
plus numpy for two floating-point sanity checks that the proof does not use.
"""
import sys, json, gzip, time, cmath, random, itertools as it
from fractions import Fraction as Fr
from collections import defaultdict
from math import factorial

t0 = time.time()
CERT = sys.argv[1] if len(sys.argv) > 1 else 'certificate_twist.json.gz'
W = cmath.exp(2j * cmath.pi / 5)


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
            assert M[i][j] == M[j][i].conj(), 'not Hermitian'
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


# ---------------- self-tests of the arithmetic ----------------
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

# ---------------- certificate ----------------
cert = json.loads(gzip.open(CERT, 'rt').read())
f = cert['cubic']
lam = Fr(cert['lam'])
fails = []
if lam != Fr(49, 625):
    fails.append('lambda is not 49/625')


def fval(s, t):
    return (f[0] * s ** 3 + f[1] * s * s * t + f[2] * s * t * t + f[3] * t ** 3) % 5


print('[2] certificate: cubic', f, ' lambda', lam, ' blocks', len(cert['blocks']))

# ---------------- P restricted to the family, exactly ----------------
pts = [(s, t) for s in range(5) for t in range(5)]
add = lambda a, b: ((a[0] + b[0]) % 5, (a[1] + b[1]) % 5)
P = defaultdict(lambda: [0] * 5)            # (I,J) -> integer counts of w^k
for u in pts:
    for v in pts:
        R = defaultdict(lambda: [0] * 5)    # ((t1,t2),(t3,t4)) -> counts
        for x in pts:
            a, b, c, d = x, add(add(x, u), v), add(x, u), add(x, v)
            e = (fval(*a) + fval(*b) - fval(*c) - fval(*d)) % 5
            R[(tuple(sorted((a[1], b[1]))), tuple(sorted((c[1], d[1]))))][e] += 1
        for (I1, J1), x1 in R.items():
            for (I2, J2), x2 in R.items():  # R * conj(R): conj term has holo J2, anti I2
                key = (tuple(sorted(I1 + J2)), tuple(sorted(J1 + I2)))
                acc = P[key]
                for i in range(5):
                    if x1[i]:
                        for j in range(5):
                            if x2[j]:
                                acc[(i - j) % 5] += x1[i] * x2[j]
target = {key: K(cnt) for key, cnt in P.items()}


def multinom(I):
    r = factorial(len(I))
    for k in set(I):
        r //= factorial(I.count(k))
    return r


for I in it.combinations_with_replacement(range(5), 4):      # N = 5 sum|g|^2
    key = (I, I)
    target[key] = target.get(key, ZERO) - K.wp(0, lam * 625 * multinom(I))
print('[3] exact coefficients of P - (49/625) N^4 on the family: %d monomials (%.1fs)'
      % (len(target), time.time() - t0))

# floating-point check that this polynomial is the stabilizer purity of z (not used by the proof)
import numpy as np
rng = np.random.default_rng(7)


def weyl_purity(psi):             # (1/25) sum_{a,b in F_5^2} |<psi|X^a Z^b|psi>|^4
    z = psi.reshape(5, 5)
    tot = 0.0
    for a in pts:
        sh = np.roll(np.roll(z, a[0], 0), a[1], 1)          # psi(x-a)
        c = np.conj(z) * sh
        ft = np.fft.fft2(c)                                  # all b at once
        tot += np.sum(np.abs(ft) ** 4)
    return tot / 25


def eval_poly(poly, g):
    tot = 0
    for (I, J), val in poly.items():
        m = np.prod([g[i] for i in I]) * np.prod([np.conj(g[j]) for j in J])
        tot += complex(val) * m
    return tot


for trial in range(3):
    g = rng.normal(size=5) + 1j * rng.normal(size=5)
    z = np.array([W ** fval(s, t) * g[t] for (s, t) in pts])
    Pw = weyl_purity(z)
    N = np.sum(np.abs(z) ** 2)
    val = eval_poly(target, g)
    assert abs(val.imag) < 1e-8 * N ** 4 and abs(val.real - (Pw - float(lam) * N ** 4)) < 1e-8 * N ** 4
print('[4] float check: polynomial matches (1/25) sum_W |<z|W|z>|^4 - (49/625) N^4 at 3 random points')

# sharpness: P = 49/625 exactly at the unit vectors g(t) = w^{d t^3 + a t + b t^2} / 5
def gpow(I, e):
    return sum(e[i] for i in I)


eq = 0
for d in range(5):
    for a in range(5):
        for b in range(5):
            e = [(d * t ** 3 + a * t + b * t * t) % 5 for t in range(5)]
            tot = ZERO
            for (I, J), cnt in P.items():
                tot = tot + K(cnt) * K.wp(gpow(I, e) - gpow(J, e))
            if tot == K.wp(0, Fr(49, 625) * 5 ** 8):
                eq += 1
                if (a, b) == (0, 0):
                    print('    equality for d = %d: cubic part (%d,%d,%d,%d)' % (d, f[0], f[1], f[2], (f[3] + d) % 5))
print('[5] exact: P = 49/625 at %d of the 125 unit vectors g(t) = w^{d t^3 + a t + b t^2}/5' % eq)
if eq == 0:
    fails.append('bound not attained')

# ---------------- the sum of squares ----------------
s_poly = defaultdict(lambda: ZERO)
pd_ok = 0
for bi, b in enumerate(cert['blocks']):
    rows = [(tuple(A), tuple(B)) for A, B in b['rows']]
    for A, B in rows:
        assert len(A) + len(B) == 4 and all(0 <= x < 5 for x in A + B)
    V = [[K.basis(e) for e in vec] for vec in b['V']]        # m vectors of length k
    S = [[K.basis(e) for e in row] for row in b['S']]        # m x m
    k, m = len(rows), len(V)
    assert all(len(vec) == k for vec in V) and len(S) == m and all(len(r) == m for r in S)
    if positive_definite(S):
        pd_ok += 1
    # Q = V S V^*  (k x k), Q[i][j] = sum_{a,c} V[a][i] S[a][c] conj(V[c][j])
    VS = [[sum((V[a][i] * S[a][c] for a in range(m) if not V[a][i].iszero()), ZERO)
           for c in range(m)] for i in range(k)]
    for i in range(k):
        for j in range(k):
            q = sum((VS[i][c] * V[c][j].conj() for c in range(m) if not V[c][j].iszero()), ZERO)
            if q.iszero():
                continue
            (Ai, Bi), (Aj, Bj) = rows[i], rows[j]
            # conj(m_i) Q_ij m_j with m = g^A conj(g)^B
            key = (tuple(sorted(Bi + Aj)), tuple(sorted(Ai + Bj)))
            s_poly[key] = s_poly[key] + q
print('[6] exact LDL*: %d of %d Gram matrices S_b are positive definite (%.1fs)' % (pd_ok, len(cert['blocks']), time.time() - t0))
if pd_ok != len(cert['blocks']):
    fails.append('a Gram matrix is not positive definite')

# ---------------- average over the 10 substitutions and compare ----------------
avg = defaultdict(lambda: ZERO)
for a in range(5):
    for (I, J), val in s_poly.items():
        key = (tuple(sorted((x + a) % 5 for x in I)), tuple(sorted((x + a) % 5 for x in J)))
        avg[key] = avg[key] + val                          # g(t) -> g(t+a)
        key = (tuple(sorted((a - x) % 5 for x in J)), tuple(sorted((a - x) % 5 for x in I)))
        avg[key] = avg[key] + val                          # g(t) -> conj(g(a-t))
bad = 0
for key in set(avg) | set(target):
    lhs = avg.get(key, ZERO) * Fr(1, 10)
    if not lhs == target.get(key, ZERO):
        bad += 1
print('[7] exact identity  P - (49/625) N^4 = (1/10) sum_tau s(tau g):  %d monomials checked, %d mismatches'
      % (len(set(avg) | set(target)), bad))
if bad:
    fails.append('identity fails on %d monomials' % bad)
if fails:
    print('REJECTED:', '; '.join(fails))
    sys.exit(1)

# floating-point end-to-end check of the identity (not used by the proof)
for trial in range(3):
    g = rng.normal(size=5) + 1j * rng.normal(size=5)
    z = np.array([W ** fval(s, t) * g[t] for (s, t) in pts])
    lhs = weyl_purity(z) - float(lam) * np.sum(np.abs(z) ** 2) ** 4
    gs = [np.array([g[(t + a) % 5] for t in range(5)]) for a in range(5)] + \
         [np.conj(np.array([g[(a - t) % 5] for t in range(5)])) for a in range(5)]
    rhs = sum(eval_poly(s_poly, h) for h in gs).real / 10
    assert abs(lhs - rhs) < 1e-8 * np.sum(np.abs(z) ** 2) ** 4
print('[8] float check: identity holds at 3 random points')

print('VERIFIED: P(z) >= (49/625) N(z)^4 for every z(s,t) = w^{f(s,t)} g(t), f = %s, g in C^5; '
      'equality at the %d rays of [5].  (%.1fs)' % (f, eq, time.time() - t0))
