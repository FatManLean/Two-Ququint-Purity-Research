Research code as run, in order. Verification does not depend on it.

1. `python3 v2sdp.py 1,0,1,1 4`: degree-8 relaxation on the family, reduced by symmetry; converges to 49/625 (`v2sdp_1011_4.log`). Writes `v2sol_1011_4.npz`.
2. `python3 v2rank.py`: in all 75 blocks, the optimal moment block has the same rank as the span of the 75 minimizers (`v2rank.log`).
3. `python3 exact_v2.py`: exact class sums of P - (49/625) N^4 and exact bases of the orthogonal complements of the minimizers' spans (`exact_v2.log`).
4. `python3 dual_face.py`: analytic centre of the dual on that face (`dual_face.log`).
5. `python3 round2_v2.py`: rounding matched in both complex embeddings of Q(w), then an exact minimum-norm correction (`round2_v2.log`).
6. `python3 pdcheck.py`: exact LDL* positivity check (`pdcheck.log`).
7. `python3 export_v2.py`: writes `certificate_twist.json.gz`.

`search_twist.py` runs 500 random local searches on the family (`search_twist.log`).

`qw.py` holds the exact arithmetic in Q(w). `v2sdp.py` builds the symmetry-reduced relaxation and `v2fam.py` the determinant test. Intermediate state files (`*.npz`, `*.pkl`) are not included.
