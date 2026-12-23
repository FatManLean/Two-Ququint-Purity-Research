Research code as run. Verification does not depend on it.

* `sicsearch.py seed runs` runs random local minimizations of P over all of C^25, using the gradient in `fastP.py`. `search.log` in the parent folder is `sicsearch.py 1 10000`.
* `spaces.py` builds the monomial bases of the nine eigenspaces. `symfind.py` finds their monomial Clifford symmetries.
* `msub.py` and `runsub.py name [stop]` run the symmetry-reduced degree-8 relaxation on one eigenspace (`run_<name>.log`).
* `mkcert.py name level` builds a certificate from the dual analytic centre. It was used for the six order-5 eigenspaces, at level 2/25.
* `kktcert.py name tau` builds a certificate from a central point of the relaxation. It was used for `c31_1`.
* `dualfix.py name level` runs the dual analytic centre from a saved relaxation point and corrects the residual. It was used for `c31_0` at level 7695/100000 (`dualfix_c31_0.log`).
* `tonpz.py` writes the certificates in the `.npz` format read by `verify_sos.py`.
