#!/usr/bin/env python3
"""Negative controls for verify_twist.py.

Runs the verifier on the six unchanged certificates (must be accepted) and on eight
corrupted sets (each must be rejected). Each set has one change. Control 6 adds to one
Gram matrix an exact direction that leaves the identity unchanged but makes the matrix
indefinite, so only the positive-definiteness check can catch it. Control 8 removes one
certificate, so only the coverage check can catch it.
"""
import sys, os, glob, json, gzip, copy, subprocess, tempfile, cmath
from fractions import Fraction as Fr
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VER = os.path.join(HERE, 'verify_twist.py')
NAMES = sorted(os.path.basename(p) for p in glob.glob(os.path.join(HERE, 'certificates', 'twist_*.json.gz')))
BASE = {n: json.loads(gzip.open(os.path.join(HERE, 'certificates', n), 'rt').read()) for n in NAMES}
W = cmath.exp(2j * cmath.pi / 5)


# minimal exact arithmetic: elements of Q(w) in the basis 1, w, w^2, w^3 (w^4 = -1-w-w^2-w^3)
def mul(a, b):
    r = [Fr(0)] * 7
    for i in range(4):
        if a[i]:
            for j in range(4):
                if b[j]:
                    r[i + j] += a[i] * b[j]
    out = [r[0] - r[4] + r[5], r[1] - r[4] + r[6], r[2] - r[4], r[3] - r[4]]   # w^5=1, w^6=w
    return out


def conj(a):          # w^k -> w^{-k}
    a0, a1, a2, a3 = a
    # w^-1 = w^4 = -1-w-w^2-w^3 ; w^-2 = w^3 ; w^-3 = w^2
    return [a0 - a1, -a1, -a1 + a3, -a1 + a2]


def addv(a, b): return [x + y for x, y in zip(a, b)]
def cplx(a): return sum(float(x) * W ** k for k, x in enumerate(a))
def parse(e): return [Fr(x) for x in e]
def dump(a): return [str(x) for x in a]


assert abs(cplx(mul([1, 2, 0, 1], [0, 1, 3, -1])) - cplx([1, 2, 0, 1]) * cplx([0, 1, 3, -1])) < 1e-9
assert abs(cplx(conj([1, 2, 5, -3])) - cplx([1, 2, 5, -3]).conjugate()) < 1e-9


def kernel_direction(block):
    """Exact Hermitian D != 0 with sum over each orbit class of the coefficients of m^* V D V^* m equal to 0."""
    rows = [(tuple(A), tuple(B)) for A, B in block['rows']]
    V = [[parse(e) for e in v] for v in block['V']]
    m, k = len(V), len(rows)

    def cls(key):
        I, J = key
        imgs = []
        for a in range(5):
            imgs.append((tuple(sorted((x + a) % 5 for x in I)), tuple(sorted((x + a) % 5 for x in J))))
            imgs.append((tuple(sorted((a - x) % 5 for x in J)), tuple(sorted((a - x) % 5 for x in I))))
        return min(imgs)

    keyof = [[cls((tuple(sorted(rows[i][1] + rows[j][0])), tuple(sorted(rows[i][0] + rows[j][1]))))
              for j in range(k)] for i in range(k)]
    classes = sorted({c for r in keyof for c in r})
    cidx = {c: n for n, c in enumerate(classes)}
    sqrt5 = [-1, 0, -2, -2]
    params = []          # (p, q, unit)
    for p in range(m):
        params += [(p, p, [1, 0, 0, 0]), (p, p, sqrt5)]
        for q in range(p + 1, m):
            params += [(p, q, u) for u in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1])]
    cols = []
    for (p, q, u) in params:
        acc = [[Fr(0)] * 4 for _ in classes]
        for i in range(k):
            for j in range(k):
                # (V D V^*)[i][j] with D[p][q] = u, D[q][p] = conj(u)
                val = mul(mul(V[p][i], u), conj(V[q][j]))
                if p != q:
                    val = addv(val, mul(mul(V[q][i], conj(u)), conj(V[p][j])))
                acc[cidx[keyof[i][j]]] = addv(acc[cidx[keyof[i][j]]], val)
        cols.append([x for a in acc for x in a])
    # exact nullspace vector of the (4*#classes) x (#params) matrix
    M = [[cols[c][r] for c in range(len(params))] for r in range(len(cols[0]))]
    piv, r = [], 0
    for c in range(len(params)):
        pr = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = 1 / M[r][c]
        M[r] = [x * iv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                fc = M[i][c]
                M[i] = [a - fc * b for a, b in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    free = next(c for c in range(len(params)) if c not in piv)
    x = [Fr(0)] * len(params)
    x[free] = Fr(1)
    for i, c in enumerate(piv):
        x[c] = -M[i][free]
    D = [[[Fr(0)] * 4 for _ in range(m)] for _ in range(m)]
    for xv, (p, q, u) in zip(x, params):
        if xv:
            D[p][q] = addv(D[p][q], [xv * t for t in u])
            if p != q:
                D[q][p] = addv(D[q][p], [xv * t for t in conj(u)])
    return D


def run(certs, label, expect_accept):
    d = tempfile.mkdtemp()
    paths = []
    for n, c in certs.items():
        p = os.path.join(d, n)
        gzip.open(p, 'wt').write(json.dumps(c))
        paths.append(p)
    out = subprocess.run([sys.executable, VER] + paths, capture_output=True, text=True, cwd=HERE)
    for p in paths:
        os.unlink(p)
    os.rmdir(d)
    accepted = out.returncode == 0 and 'VERIFIED' in out.stdout
    good = accepted == expect_accept
    print('%-66s %-9s (expected %s)%s' % (label, 'ACCEPTED' if accepted else 'REJECTED',
                                         'accept' if expect_accept else 'reject', '' if good else '   <-- WRONG'))
    for l in (out.stdout + out.stderr).splitlines():
        if 'FAILED' in l or 'NOT CERTIFIED' in l or l.startswith(('REJECTED', 'Traceback')):
            print('      ' + l.strip())
    return good


def variant(name, change):
    certs = copy.deepcopy(BASE)
    change(certs[name])
    return certs


results = [run(BASE, '0. six unchanged certificates', True)]


def c1(c):
    S = c['blocks'][0]['S']
    S[0][1] = dump(addv(parse(S[0][1]), [Fr(1, 10 ** 30), 0, 0, 0]))
    S[1][0] = dump(addv(parse(S[1][0]), [Fr(1, 10 ** 30), 0, 0, 0]))
results.append(run(variant('twist_1011.json.gz', c1), '1. one Gram entry changed by 1e-30 (stays Hermitian)', False))
results.append(run(variant('twist_1020.json.gz', lambda c: c['blocks'].pop(len(c['blocks']) // 2)),
                   '2. one block removed', False))
results.append(run(variant('twist_0100.json.gz', lambda c: c.update(lam=str(Fr(49, 625) + Fr(1, 10 ** 9)))),
                   '3. level raised by 1e-9', False))
results.append(run(variant('twist_1020.json.gz', lambda c: c.update(cubic=[1, 0, 3, 0])),
                   '4. certificate relabelled with the cubic (1,0,3,0)', False))


def c5(c):
    c['blocks'][3]['S'] = [[dump([-x for x in parse(e)]) for e in r] for r in c['blocks'][3]['S']]
results.append(run(variant('twist_0010.json.gz', c5), '5. one Gram matrix negated', False))


def c6(c):
    bi = max(range(len(c['blocks'])), key=lambda i: len(c['blocks'][i]['S']))
    D = kernel_direction(c['blocks'][bi])
    S = [[parse(e) for e in r] for r in c['blocks'][bi]['S']]
    Sn = np.array([[cplx(e) for e in r] for r in S])
    Dn = np.array([[cplx(e) for e in r] for r in D])
    ev = np.linalg.eigvalsh(Dn)
    t = Fr(int(np.ceil(2 * np.linalg.eigvalsh(Sn)[-1] / max(-ev[0], ev[-1]))) + 1)
    if -ev[0] < ev[-1]:
        t = -t
    S2 = [[addv(S[i][j], [t * x for x in D[i][j]]) for j in range(len(S))] for i in range(len(S))]
    assert np.linalg.eigvalsh(np.array([[cplx(e) for e in r] for r in S2]))[0] < 0
    c['blocks'][bi]['S'] = [[dump(e) for e in r] for r in S2]
results.append(run(variant('twist_1011.json.gz', c6), '6. identity kept, one Gram matrix made indefinite', False))


def c7(c):
    bi = next(i for i, b in enumerate(c['blocks']) if any(conj(parse(e)) != parse(e) for v in b['V'] for e in v))
    c['blocks'][bi]['V'] = [[dump(conj(parse(e))) for e in v] for v in c['blocks'][bi]['V']]
results.append(run(variant('twist_1011.json.gz', c7), "7. one block's V replaced by its complex conjugate", False))
certs = copy.deepcopy(BASE)
del certs['twist_1000.json.gz']
results.append(run(certs, '8. the certificate for the orbit of (1,0,0) removed', False))

print('all controls behaved as expected' if all(results) else 'SOME CONTROL FAILED')
sys.exit(0 if all(results) else 1)
