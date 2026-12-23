#!/usr/bin/env python3
"""Verifier for symmetric sum-of-squares certificates on monomial subspaces of C^25.

A certificate gives a subspace E spanned by e_j = sum_{(x,e) in coords[j]} z^e |x>  (z = exp(2 pi i/15),
disjoint supports, x = 5s+t for (s,t) in F_5^2), a level lam, a list of maps T (alpha -> T alpha with
(T alpha)_{perm j} = z^{chi_j} alpha_j, or conj(alpha_j)), and blocks (rows m_i = alpha^{A_i} conj(alpha)^{B_i},
complex W, Hermitian Q).  With sigma_b = (W^* m)^* Q (W^* m) >= 0 when Q is positive definite, the verifier checks

    P(psi) - lam N(psi)^4 = (1/|T|) sum_T sum_b sigma_b(T alpha) + r(alpha),    psi = sum_j alpha_j e_j,

coefficient by coefficient, with rigorous floating-point error bounds, and bounds |r| <= rho N^4.
Then P >= (lam - rho) N^4 on E.  P(psi) = sum_{u,v} |sum_x psi_x psi_{x+u+v} conj(psi_{x+u} psi_{x+v})|^2
(= (1/25) sum_W |<psi|W|psi>|^4) is rebuilt here from the definition.
"""
import sys, pickle, math, itertools as it
from fractions import Fraction
from collections import defaultdict
import numpy as np

U = 2.0 ** -53
Z = np.exp(2j * np.pi * np.arange(15) / 15)


def gam(n): return n * U / (1 - n * U)


def certify_pd(M):
    """rigorous: True if the real symmetric matrix M (floats, taken exactly) is positive definite"""
    n = len(M); d = np.diag(M).copy()
    if not (d > 0).all(): return False
    sc = 2.0 ** (-np.round(np.log2(d) / 2)); A = M * sc[:, None] * sc[None, :]
    g = gam(n + 1); mu = 8 * g * n
    A[np.arange(n), np.arange(n)] -= mu
    try: L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError: return False
    R2 = math.fsum((L ** 2).ravel().tolist()) * (1 + 1e-6)
    err = U * float(np.abs(np.diag(M) * sc * sc - mu).max()) + g * R2
    return mu > err


def check(cert, log=print):
    coords = cert['coords']; k = len(coords); lam = Fraction(cert['lam'])
    jx = -np.ones(25, int); ex = np.zeros(25, int); size = np.zeros(k, int)
    for j, c in enumerate(coords):
        for (x, e) in c:
            assert jx[x] < 0, 'supports overlap'
            jx[x] = j; ex[x] = e % 15
        size[j] = len(c)
    add = lambda a, b: 5 * ((a // 5 + b // 5) % 5) + (a % 5 + b % 5) % 5
    # --- exact coefficients of P in Z[z]: (A,B) -> counts
    P = defaultdict(lambda: [0] * 15)
    for u in range(25):
        for v in range(25):
            R = defaultdict(lambda: [0] * 15)
            for x in range(25):
                a, b, c, d = x, add(add(x, u), v), add(x, u), add(x, v)
                if min(jx[a], jx[b], jx[c], jx[d]) < 0: continue
                R[(tuple(sorted((jx[a], jx[b]))), tuple(sorted((jx[c], jx[d]))))][(ex[a] + ex[b] - ex[c] - ex[d]) % 15] += 1
            items = list(R.items())
            for (I, J), r1 in items:
                for (K, L), r2 in items:
                    acc = P[(tuple(sorted(I + L)), tuple(sorted(J + K)))]
                    for i1 in range(15):
                        if r1[i1]:
                            for i2 in range(15):
                                if r2[i2]: acc[(i1 - i2) % 15] += r1[i1] * r2[i2]
    # float check of the polynomial against the Weyl-operator definition
    rng = np.random.default_rng(3)
    w5 = np.exp(2j * np.pi / 5)
    for _ in range(2):
        a = rng.normal(size=k) + 1j * rng.normal(size=k)
        psi = np.zeros(25, complex)
        for x in range(25):
            if jx[x] >= 0: psi[x] = a[jx[x]] * Z[ex[x]]
        zz = psi.reshape(5, 5); tot = 0
        for a0, a1 in it.product(range(5), repeat=2):
            for b0, b1 in it.product(range(5), repeat=2):
                Wpsi = np.array([[w5 ** ((b0 * ((s - a0) % 5) + b1 * ((t - a1) % 5)) % 5) * zz[(s - a0) % 5, (t - a1) % 5]
                                  for t in range(5)] for s in range(5)])
                tot += abs(np.vdot(zz.ravel(), Wpsi.ravel())) ** 4
        poly = sum(complex(np.dot(cnt, Z)) * np.prod(a[list(A)]) * np.prod(np.conj(a[list(B)])) for (A, B), cnt in P.items())
        assert abs(poly - tot / 25) < 1e-9 * abs(tot), 'polynomial does not match the definition'
    # --- sigma: coefficients with error bounds
    mons = list(it.combinations_with_replacement(range(k), 4)); mi = {A: i for i, A in enumerate(mons)}; nM = len(mons)
    sig = np.zeros(nM * nM, complex); sigerr = np.zeros(nM * nM); sigabs = np.zeros(nM * nM); nterms = np.zeros(nM * nM, int)
    pd_ok = 0
    for b in cert['blocks']:
        rows = [(tuple(A), tuple(B)) for A, B in b['rows']]; W = np.asarray(b['W']); Q = np.asarray(b['Q'])
        m = Q.shape[0]
        assert np.array_equal(Q, Q.conj().T), 'Q not Hermitian'
        E = np.block([[Q.real, -Q.imag], [Q.imag, Q.real]])
        if certify_pd(E): pd_ok += 1
        G = W @ Q @ W.conj().T
        Gerr = gam(4 * m + 4) * (np.abs(W) @ np.abs(Q) @ np.abs(W).T) * 1.01
        hol = np.array([[mi[tuple(sorted(Bi + Aj))] for (Aj, Bj) in rows] for (Ai, Bi) in rows])
        ant = np.array([[mi[tuple(sorted(Ai + Bj))] for (Aj, Bj) in rows] for (Ai, Bi) in rows])
        idx = (hol * nM + ant).ravel()
        np.add.at(sig, idx, G.ravel()); np.add.at(sigerr, idx, Gerr.ravel()); np.add.at(sigabs, idx, np.abs(G).ravel())
        np.add.at(nterms, idx, 1)
    sigerr += gam(int(nterms.max()) + 1) * (sigabs + sigerr)
    # --- Reynolds average over the listed maps
    acc = np.zeros(nM * nM, complex); accerr = np.zeros(nM * nM); accabs = np.zeros(nM * nM)
    ii, jj = np.meshgrid(np.arange(nM), np.arange(nM), indexing='ij')
    for (perm, chi, cj) in cert['group']:
        perm = np.array(perm); chi = np.array(chi) % 15; inv = np.argsort(perm)
        assert sorted(perm) == list(range(k)) and all(size[perm[j]] == size[j] for j in range(k)), 'map does not preserve N'
        img = np.array([mi[tuple(sorted(inv[list(A)]))] for A in mons]); ph = np.array([int(chi[inv[list(A)]].sum()) for A in mons])
        phase = Z[(ph[ii] - ph[jj]) % 15]
        tgt = (img[jj] * nM + img[ii]) if cj else (img[ii] * nM + img[jj])
        val = sig.reshape(nM, nM) * phase
        np.add.at(acc, tgt.ravel(), val.ravel())
        np.add.at(accerr, tgt.ravel(), (sigerr.reshape(nM, nM) + 3 * U * np.abs(val)).ravel())
        np.add.at(accabs, tgt.ravel(), np.abs(val).ravel())
    ng = len(cert['group'])
    acc /= ng; accerr = (accerr + gam(ng + 1) * accabs) / ng * (1 + 4 * U)
    # --- target P - lam N^4
    T = np.zeros(nM * nM, complex); Terr = np.zeros(nM * nM)
    for (A, B), cnt in P.items():
        p = mi[A] * nM + mi[B]; T[p] += complex(np.dot(cnt, Z)); Terr[p] += 20 * U * sum(abs(c) for c in cnt)
    lamf = float(lam); lamerr = abs(Fraction(lamf) - lam)
    for A in mons:
        coef = math.factorial(4)
        for j in set(A): coef //= math.factorial(A.count(j))
        coef *= int(np.prod(size[list(A)]))
        p = mi[A] * nM + mi[A]; T[p] -= lamf * coef; Terr[p] += float(lamerr) * coef + 4 * U * lamf * coef
    res = np.abs(acc - T) * (1 + 4 * U) + accerr + Terr
    # --- absorption: |a^A abar^B| <= b_AB N^4
    bnd = np.zeros(nM * nM)
    for A in mons:
        for B in mons:
            e = np.bincount(list(A) + list(B), minlength=k)
            bnd[mi[A] * nM + mi[B]] = math.prod((e[j] / (8 * size[j])) ** (e[j] / 2) for j in range(k) if e[j]) * (1 + 1e-12)
    rho = math.fsum((res * bnd).tolist()) * (1 + 1e-9)
    bound = float(lam) - rho - float(lamerr)
    log('    blocks %d (positive definite %d)  maps %d  max coefficient residual %.2e  absorbed %.2e  P >= %.10f'
        % (len(cert['blocks']), pd_ok, ng, float(res.max()), rho, bound))
    return pd_ok == len(cert['blocks']), bound


def load(f):
    z = np.load(f, allow_pickle=False); off = z['coord_off']
    coords = [list(zip(z['coord_x'][off[j]:off[j + 1]].tolist(), z['coord_e'][off[j]:off[j + 1]].tolist())) for j in range(len(off) - 1)]
    group = [(z['group_perm'][i].tolist(), z['group_chi'][i].tolist(), int(z['group_conj'][i])) for i in range(len(z['group_conj']))]
    blocks = []
    for i in range(int(z['nblocks'])):
        A = z['b%d_A' % i]; B = z['b%d_B' % i]
        blocks.append(dict(rows=[(tuple(a), tuple(b)) for a, b in zip(A.tolist(), B.tolist())], W=z['b%d_W' % i], Q=z['b%d_Q' % i]))
    return dict(coords=coords, group=group, lam=str(z['lam']), blocks=blocks)


if __name__ == '__main__':
    for f in sys.argv[1:]:
        cert = load(f)
        try: ok, bound = check(cert)
        except AssertionError as e: ok, bound = False, float('nan'); print('    ' + str(e))
        good = ok and bound > 1 / 13
        print('%s: %s  P >= %.10f on the subspace  (1/13 = %.10f)' % (f, 'OK' if good else 'FAILED', bound, 1 / 13))
        if not good: sys.exit(1)
