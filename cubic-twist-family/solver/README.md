Research code as run. Verification does not depend on it.

For each class representative `f` (written `a,b,c,d` for the coefficients of s^3, s^2 t, s t^2, t^3):

1. `python3 v2sdp.py a,b,c,d 4`: degree-8 relaxation on the family, reduced by symmetry (`v2sdp_<f>.log`). Writes `v2sol_<f>_4.npz`.
2. `python3 v2rank.py a,b,c,d`: for the three tight classes, every optimal moment block has the same rank as the span of the cubic-state minimizers (`v2rank_<f>.log`).
3. `python3 twist_cert.py a,b,c,d [level]`: exact face, analytic centre of the dual, rounding matched in both complex embeddings of Q(w), exact minimum-norm correction, exact LDL* check, and export to `twist_<f>.json.gz` (`twist_cert_<f>.log`).

The certificates were built with

    python3 twist_cert.py 1,0,1,1
    python3 twist_cert.py 1,0,2,0
    python3 twist_cert.py 0,1,0,0
    python3 twist_cert.py 1,0,0,0 1/10
    python3 twist_cert.py 0,0,1,0 1/10
    python3 twist_cert.py 0,0,0,0 3/10

and a rerun in a clean directory reproduced all six byte for byte, in about 40 seconds each.

`search_all.py` runs 300 random local searches per class (`search_all.log`). `endtoend.py` takes 24 random cubic polynomials, with all lower-order terms, across all six directions. It minimizes P over g, using the Weyl-operator definition directly, and never goes below 49/625 (`endtoend.log`).

`qw.py` holds the exact arithmetic in Q(w). `v2sdp.py` builds the symmetry-reduced relaxation, and `v2fam.py` holds the determinant test. Intermediate state files (`*.npz`, `*.pkl`) are not included.
