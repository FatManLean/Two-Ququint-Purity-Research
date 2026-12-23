Research code as run, in order. Verification does not depend on it.

1. `run_v.py S3 4` — degree-8 relaxation on the 7-dimensional space V; converges to 49/625 (`s3_4.log`).
2. `analyze.py`, `faceloc.py`, `faceloc2.py` — rank of the optimal face (24 per block) and its dimension (3).
3. `allmin.py`, `group7.py`, `horb.py` — random searches for minimizers in V, the 120-element orbit, and its four monomial orbits.
4. `far2.py`, `far2_cont.py` — degree-8 relaxation with caps excluded, localizing constraints added as growing subspaces (`far2.log`, `far2c.log`).
5. `dual_center.py 78401/1000000 far2_best.pkl` — strictly feasible dual at level 0.078401 (`dc.log`).
6. `build_cert_s3.py` — writes `certificate_s3_far.npz`.

`f25.py`, `vsos.py`, `lmi.py`, `lmicut.py` and `loc.py` are shared modules. Intermediate state files (`*.npz`, `*.pkl`) are not included.
