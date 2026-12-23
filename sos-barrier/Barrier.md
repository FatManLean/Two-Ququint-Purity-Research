# Degree 12 is not enough for two ququints

FatManLean · Research note, computer-verified · 23 December 2026

## Result

Write $z\in\mathbb C^{25}$ for an unnormalized two-ququint vector, $N=|z|^2$, and
$$P(z)=\frac1{25}\sum_{W}|\langle z|W|z\rangle|^4,$$
summed over the 625 Weyl operators, so that $P/N^4$ is the stabilizer purity.

**Theorem (computer-verified).** Let
$$c_0=\frac{1816377016254179215}{23611832414347673167}=0.07692655887\ldots$$
For every $c>c_0$ there is no identity
$$P\,N^2-c\,N^6=q_1^2+\cdots+q_m^2$$
with real polynomials $q_i$ in $\operatorname{Re}z,\operatorname{Im}z$.

So a degree-12 sum-of-squares certificate of this form cannot prove more than $P\ge0.0769266$ for unit vectors. That is the known bound $1/13=0.0769231$ plus $3.5\times10^{-6}$, far below the conjectured $49/625=0.0784$.

The two-qutrit proof in [FatManLean/two-qutrit-stabilizer-purity](https://github.com/FatManLean/two-qutrit-stabilizer-purity) is certified at degree 20. It shows that degree 18 fails for a family of certificates that includes this form. This note makes the matching statement for two ququints at degree 12. [Issue #110 of open_quantum_problems](https://github.com/jpbruneton/open_quantum_problems/issues/110) certifies a barrier at $2/(p^2+1)$ for degree 8 and $p=2,3,5$. This note extends that barrier to degree 12 for $p=5$.

## Why a functional rules out certificates

Suppose such an identity holds. The left side is homogeneous of degree 12, so each $q_i$ is homogeneous of degree 6. Write $q_i=\sum_l g_{i,l}$ with $g_{i,l}$ of bidegree $(l,6-l)$ in $(z,\bar z)$. Reality gives $g_{i,6-l}=\overline{g_{i,l}}$.

Let $L$ be a linear functional on polynomials that vanishes outside bidegree $(6,6)$. Then $L(q_i^2)=\sum_l L(g_{i,l}\overline{g_{i,l}})$. Each term is a quadratic form in the coefficients of $g_{i,l}$ whose matrix is the moment matrix $M_l$ of $L$.

If every $M_l$ is positive semidefinite and $L(N^6)>0$, applying $L$ to the identity gives $c\le L(PN^2)/L(N^6)$.

## The certificate

`certificate_degree12.npz` holds 5,234 integers $Y$, one for each class of monomial pairs $(z_I,\bar z_J)$ with $|I|=|J|=6$. It also stores a representative pair for each class.

$L(z_I\bar z_J)=Y[\mathrm{class}(I,J)]$ when $I$ and $J$ have equal weights $(\sum x,\sum y,\sum x^2,\sum y^2,\sum xy)\bmod5$, and $0$ otherwise. The classes are orbits under AGL(2,5) and under swapping $I$ and $J$.

$Y$ is $(1-10^{-4})$ times a numerical minimizer plus $10^{-4}$ times the Haar moments, scaled to integers.

`verify_barrier.py` checks the following.

1. **Invariance.** The class map is invariant under five generators of AGL(2,5) and under the swap. This is checked on all 113,545,425 balanced pairs.
2. **Value, exact.** $L(N^6)>0$, and $L(PN^2)/L(N^6)=c_0$ exactly. Both rows are built in integer arithmetic from $P=\sum_{u,v}|\sum_x z_xz_{x+u+v}\bar z_{x+u}\bar z_{x+v}|^2$. The verifier confirms on random states that this row reproduces the Weyl-operator purity.
3. **Positivity.** Every $M_l$ for $l=3,\dots,6$ is positive definite.
   * $M_l$ is block diagonal over the 3,125 weight differences.
   * Invariance makes blocks in one orbit equal up to a permutation, so one block per orbit suffices. That is $8+5+5+5=23$ blocks, of sizes 159 to 5,525.
   * The swap symmetry makes $M_{6-l}$ equal to $M_l$ after relabelling.
   * Each block is scaled exactly by powers of two and shifted by $-\mu I$. It is then factored by an unblocked floating-point Cholesky. Higham's backward-error bound (*Accuracy and Stability of Numerical Algorithms*, Thm 10.3), as used in Rump's positive-definiteness test (BIT 2006), shows that the exact block is positive definite. In every block, $\mu$ is about 9 times the rounding bound.

`controls.py` shows that the checker rejects three bad inputs: a block with one broken entry, a block whose smallest eigenvalue is pushed just below zero, and a class map with one pair relabelled.

## Reproduction

    python3 verify_barrier.py certificate_degree12.npz 6
    python3 controls.py

The verifier takes about one minute on two cores. It needs Python 3.10+, NumPy and Numba. Expected output is in `verify_degree12.log` and `controls.log`.

## Numerical context, not certified

* The full degree-12 problem converges numerically to $1/13$ (`solver/obs6.log`).
* A degree-14 run with part of the constraints also stayed at $1/13$.
* At degree 14, the same code reaches 0.43748 for two qubits (exact value $7/16=0.4375$) and 0.20440 for two qutrits ($17/81=0.20988$).

So the method that settled two qubits and two qutrits needs much higher degree for two ququints, or a different idea.

`solver/` holds the research code that produced the certificate, as run. Verification does not depend on it. `obs6.py` expects `lev_5_6.npz` from `python3 engine.py 5 6` and `basis_5_6.npz` saved by `run56.py`.

## Limits

* This rules out only certificates of the form above. It does not cover sphere-constrained certificates with general multipliers, certificates with extra terms such as the cubic term in the two-qutrit proof, or higher degrees.
* The positivity check is a rigorous floating-point argument. It relies on IEEE double arithmetic and on Numba not reordering sums, which it does only when fast-math is enabled. Fast-math is not enabled here.

## Provenance

Anthropic's Claude computed the certificate, wrote the verifier and drafted this note for FatManLean. No human peer review.
