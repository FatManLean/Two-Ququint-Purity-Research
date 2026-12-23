#!/usr/bin/env python3
"""Negative controls for verify_sos.py: the unchanged certificate must pass, each corruption must fail."""
import sys, os, subprocess, tempfile, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, 'certificates', 'c16_0.npz')
base = dict(np.load(SRC, allow_pickle=False))
def run(d, label, expect):
    fd, path = tempfile.mkstemp(suffix='.npz'); os.close(fd); np.savez_compressed(path, **d)
    out = subprocess.run([sys.executable, os.path.join(HERE, 'verify_sos.py'), path], capture_output=True, text=True); os.unlink(path)
    acc = out.returncode == 0; good = acc == expect
    last = [l for l in (out.stdout + out.stderr).strip().splitlines() if l.strip()][-2:]
    print('%-58s %-8s (expected %s)%s' % (label, 'ACCEPTED' if acc else 'REJECTED', 'accept' if expect else 'reject', '' if good else '  <-- WRONG'))
    for l in last: print('      ' + l.strip()[:150])
    return good
res = [run(base, '0. unchanged certificate', True)]
d = dict(base); d['lam'] = np.array('9/100'); res.append(run(d, '1. level raised to 9/100 (above the relaxation value)', False))
d = dict(base); Q = d['b0_Q'].copy(); Q[0, 1] += 1e-2; Q[1, 0] += 1e-2; d['b0_Q'] = Q
res.append(run(d, '2a. one Gram entry changed by 1e-2: residual absorbed', True))
d = dict(base); Q = d['b0_Q'].copy(); s = 3 * abs(Q).max(); Q[0, 1] += s; Q[1, 0] += s; d['b0_Q'] = Q
res.append(run(d, '2b. one Gram entry changed by 3 x its largest entry', False))
d = dict(base); d['b3_Q'] = -d['b3_Q']; res.append(run(d, '3. one Gram matrix negated', False))
d = dict(base); n = len(d['group_conj']) // 2
for kk in ('group_perm', 'group_chi', 'group_conj'): d[kk] = d[kk][:n]
res.append(run(d, '4. half of the symmetry maps removed', False))
d = dict(base); e = d['coord_e'].copy(); e[:5] = (e[:5] + 3) % 15; d['coord_e'] = e; res.append(run(d, '5. one basis vector changed (different subspace)', False))
d = dict(base); d['b1_W'] = d['b1_W'] * 1.001; res.append(run(d, '6. one block basis scaled by 1.001', False))
print('all controls behaved as expected' if all(res) else 'SOME CONTROL FAILED'); sys.exit(0 if all(res) else 1)
