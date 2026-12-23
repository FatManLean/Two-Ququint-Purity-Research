# A two-ququint SIC would have no unitary symmetry

FatManLean · Research note, computer-assisted · 23 December 2026

## Why this matters for the conjecture

Write $W_w=\omega^{3a\cdot b}X^aZ^b$ for $w=(a,b)\in\mathbb F_5^4$, $\omega=e^{2\pi i/5}$, and $c_\psi(w)=\langle\psi|W_w|\psi\rangle$. For a unit vector $\psi\in\mathbb C^{25}$,
$$P(\psi)=\frac1{25}\sum_w|c_\psi(w)|^4\ \ge\ \frac1{13},$$
because $\sum_{w\ne0}|c_\psi(w)|^2=24$ and Cauchy–Schwarz applies to the 624 nonidentity terms. Equality holds exactly when $|c_\psi(w)|^2=1/26$ for every $w\ne0$. Such a $\psi$ is the fiducial vector of a SIC (a symmetric informationally complete measurement) that is covariant under the two-ququint Weyl group $\mathbb Z_5^4$, rather than the usual cyclic group $\mathbb Z_{25}^2$.

So any improvement of the bound $1/13$ that holds for every state is equivalent to proving that no such SIC exists. Whether one exists is open. This note proves a structural restriction and reports a search.

## Result

**Theorem (computer-assisted).** Suppose $\psi$ is a fiducial of a two-ququint Weyl-covariant SIC, and $C$ is a Clifford unitary with $C\psi\propto\psi$. Then $C$ is a scalar.

So a fiducial has trivial stabilizer in the unitary Clifford group. Its orbit therefore has the largest possible size.

**Search.** In 10,000 random local minimizations of $P$ over all of $\mathbb C^{25}$, the smallest value found was $49/625$, reached 763 times. No run went below it (`search.log`). A fiducial would have value $1/13<49/625$.

**Not covered.** Fiducials whose only symmetries are antiunitary. Up to Clifford equivalence these are the real fiducials, since an antiunitary involution in the extended Clifford group is a real structure. Fiducials with no symmetry at all are not covered either.

## Proof

**Lemma 1 (reduction).** Suppose some nonscalar Clifford unitary fixes the ray of $\psi$. Then a Clifford unitary $C$ of prime order fixes it, and $C$ is not a Weyl operator. A Weyl operator $W_a$ fixing $\psi$ would give $|c(a)|=1$.

So $C=W_aU_S$, where $U_S$ is the metaplectic unitary of some $S\in Sp(4,5)$ of prime order $r\in\{2,3,5,13\}$. Conjugating by a Clifford unitary maps fiducials to fiducials, so $S$ can be any representative of its conjugacy class. Prime order means $C^r\propto I$, so $(I+S+\dots+S^{r-1})a=0$.

* If $r\ne5$, this forces $a\in\operatorname{im}(S-I)$, and a Weyl conjugation removes $a$.
* If $r=5$, $S$ is unipotent and every $a$ is allowed. It suffices to take $a$ from representatives of $\mathbb F_5^4/\operatorname{im}(S-I)$ modulo the centralizer of $S$.

Then $\psi$ lies in an eigenspace $E$ of $C$.

**Lemma 2 (involutions).** If $r=2$, no fiducial exists.

*Proof.* An involution $S$ acts as $-1$ on a symplectic subspace $Q$ (of dimension 2 or 4) and as $+1$ on $Q^\perp$. Its metaplectic unitary is the parity operator of $Q$, $U=5^{-\dim Q/2}\sum_{u\in Q}W_u$, which satisfies $UW_wU^\dagger=W_{Sw}$.

Let $\psi$ be an eigenvector of $U$. For $w\in Q$, $c(w)=c(Sw)=c(-w)=\overline{c(w)}$, so $c(w)=\pm1/\sqrt{26}$.

Let $\Pi=(I\mp U)/2$ be the projector onto the other eigenspace. Then $\Pi\psi=0$. Since $\Pi$ lies in the span of $\{W_u:u\in Q\}$,
$$0=\operatorname{tr}(\Pi\,|\psi\rangle\langle\psi|)=\frac1{25}\Big(\operatorname{tr}\Pi+\frac1{\sqrt{26}}\sum_{u\in Q\setminus0}\pm\operatorname{tr}(\Pi W_u^\dagger)\Big).$$
The traces $\operatorname{tr}(\Pi W_u^\dagger)$ lie in $\mathbb Q(\omega)$, and $\operatorname{tr}\Pi\in\{10,12,13,15\}$ is nonzero. So $\sqrt{26}\in\mathbb Q(\omega)$. But the only quadratic subfield of $\mathbb Q(\omega)$ is $\mathbb Q(\sqrt5)$, and $130$ is not a square. $\square$

**Tests for the other orders.** A fiducial satisfies three facts:

* every stabilizer basis has $\sum_xp_x^2=1/13$;
* every symplectic-plane reduced state has purity $5/13$;
* $|c(w)|=1/\sqrt{26}$ for all $w\ne0$.

So an eigenspace $E$ holds no fiducial if any of the following holds:

* **[T1]** $E$ lies in the span of at most 12 states of some stabilizer basis. Then $\sum p^2\ge1/12$.
* **[T2]** For some symplectic plane, every state of $E$ has reduced rank at most 2. Then the purity is at least $1/2$.
* **[T3]** For some $w$, the compression of $W_w$ to $E$ has numerical radius below $1/\sqrt{26}$.
* **[SOS]** A sum-of-squares certificate proves $P\ge\lambda>1/13$ on $E$.

**Classification** (`verify_symmetry.py`). $Sp(4,5)$ has 9,360,000 elements and 60 conjugacy classes, of which 13 have prime order. The script enumerates the group and its classes exactly, builds every relevant $C=W_aU_S$, and tests each eigenspace.

* Lemma 2 handles orders 2.
* T1, T2 or T3 handle all other eigenspaces except nine.
* The nine remaining eigenspaces belong to the two regular unipotent classes of order 5 and to the class of multiplication by an element of order 3 in $\mathbb F_{25}$. Each has a monomial basis.
  * The six eigenspaces of dimension 5 and 6 for the regular unipotent classes have certificates proving $P\ge2/25$.
  * The order-3 eigenspace of dimension 9 has a certificate proving $P\ge0.07695$. The one of dimension 8 has $P\ge0.07760$. The other 8-dimensional eigenspace is its complex conjugate, so the same bound holds. For comparison, $1/13=0.076923$.
* In total 170 eigenspaces are examined. Lemma 2 excludes 4, T1 26, T2 23, T3 108, and the certificates 9.
* The tightest floating-point test is a T3 case with numerical radius 0.1929, against $1/\sqrt{26}=0.1961$.

**The certificates** (`verify_sos.py`, `certificates/`). Each one is an identity
$$P-\lambda N^4=\frac1{|T|}\sum_{g\in T}\sum_b \sigma_b\circ g\;+\;r,\qquad \sigma_b=(W_b^*m_b)^*Q_b(W_b^*m_b),$$
on the subspace. Here $T$ is a listed set of monomial Clifford symmetries of the subspace, $m_b$ are monomials of bidegree $(4,4)$, and the $Q_b$ are positive definite.

The verifier rebuilds $P$ from its definition and checks it against the Weyl operators. It then checks the identity coefficient by coefficient with floating-point error bounds, confirms every $Q_b$ positive definite with a rigorous Cholesky test, and absorbs the residual $r$ using $|\alpha^A\bar\alpha^B|\le\prod_j(e_j/8s_j)^{e_j/2}N^4$.

## Reproduction

    python3 verify_sos.py certificates/*.npz
    python3 verify_symmetry.py

The checks need Python 3.10+, NumPy and SciPy. `verify_sos.py` takes about 10 seconds for all eight certificates. `verify_symmetry.py` takes about 4 minutes and needs a few GB of memory. `controls_sos.py` shows that the certificate check rejects corrupted certificates: a raised level, a negated or heavily changed Gram matrix, missing symmetry maps, a changed subspace, and a rescaled block basis. It also accepts a certificate whose small Gram error is absorbed in the residual. Expected output is in the `.log` files. `solver/` holds the research code. Verification does not depend on it.

## Limits

* The theorem says nothing about fiducials with no unitary symmetry. Those are the open core of the problem.
* Lemma 2 is proved by hand. The classification and tests T1–T3 use floating point. Each such test is reported with its margin, and the margins are many orders of magnitude above the rounding errors.

## Provenance

Anthropic's Claude found the argument and the certificates, wrote the checks and drafted this note for FatManLean. No human peer review.
