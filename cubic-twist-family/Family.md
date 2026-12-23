# The conjecture holds on every cubic-twisted line family

FatManLean · Research note, computer-assisted · 23 December 2026

## Result

Write two-ququint vectors as functions on $\mathbb F_5^2$ and let $\omega=e^{2\pi i/5}$. For a unit vector $\psi$, the stabilizer purity is $P(\psi)=\frac1{25}\sum_{a,b\in\mathbb F_5^2}|\langle\psi,X^aZ^b\psi\rangle|^4$.

**Theorem (computer-assisted, exact).** Let $c:\mathbb F_5^2\to\mathbb F_5$ be a polynomial of degree at most 3, and let $L\subset\mathbb F_5^2$ be a line through 0. Every unit vector of the form
$$\psi(x)=\omega^{c(x)}g(x),\qquad g\text{ constant on each coset of }L,$$
has
$$P(\psi)\ge\frac{49}{625}.$$

For fixed $c$ and $L$, these vectors form a 5-dimensional subspace. Taking $g$ constant gives the cubic state $\omega^{c}/5$. So every cubic state lies in six such subspaces, one for each direction $L$. $P$ is invariant under Clifford unitaries and complex conjugation, so the bound also holds on every Clifford image of these subspaces.

After a change of coordinates (below), the subspace is $T_f=\{\omega^{f(s,t)}g(t):g\in\mathbb C^5\}$ with $f=c_0s^3+c_1s^2t+c_2st^2$. The 125 choices of $(c_0,c_1,c_2)$ fall into six classes:

| Class | Forms | Bound proved | Where $P=49/625$ is attained |
|---|---:|---|---|
| $(1,0,1)$ | 40 | $49/625$ | 75 cubic-state rays |
| $(1,0,2)$ | 40 | $49/625$ | 50 cubic-state rays |
| $(0,1,0)$ | 20 | $49/625$ | 50 cubic-state rays |
| $(1,0,0)$ | 20 | $1/10$ | nowhere |
| $(0,0,1)$ | 4 | $1/10$ | nowhere |
| $(0,0,0)$ | 1 | $3/10$ | nowhere |

In the first three classes the subspace contains cubic states whose cubic part passes the determinant test, and the bound is sharp there. In the other three it contains none, and the proved bound is well above $49/625$. Random searches put the minima of those three at $0.12$, $0.104$ and $1/3$ (`solver/search_all.log`).

Every step is exact arithmetic over $\mathbb Q(\omega)$. Unlike [the 7-dimensional family](../s3-family/Family.md), the proof uses no floating-point error bounds and does not rely on the local theorem.

## Reduction to six certificates

1. **Direction.** For $A\in GL_2(\mathbb F_5)$, the permutation $(U_A\psi)(x)=\psi(A^{-1}x)$ is a Clifford unitary. Pick $A$ with $A(L)$ the $s$-axis. Then $U_A$ maps the subspace for $(c,L)$ onto the subspace for $c\circ A^{-1}$ and the $s$-axis. So assume $\psi(s,t)=\omega^{c(s,t)}g(t)$.
2. **Lower-order terms.** Write $c=f+q+h$. Here $f=c_0s^3+c_1s^2t+c_2st^2$, $q$ collects the terms of degree at most 2 that contain $s$, and $h$ depends on $t$ alone. The factor $\omega^{h(t)}$ goes into $g$. The diagonal phase $\omega^{q(x)}$ is a Clifford unitary, since $q$ has degree at most 2. So it is enough to bound $P$ on $T_f$.
3. **Changes of coordinates and conjugation.** For $\lambda,\mu\ne0$ and any $\kappa$, the map $(s,t)\mapsto(\lambda s+\kappa t,\mu t)$ preserves the lines $t=\text{const}$. So $U_A$ maps $T_f$ onto $T_{f'}$, where $f'$ is the transformed form. Its $t^3$ term again goes into $g$. Complex conjugation maps $T_f$ onto $T_{-f}$ and preserves $P$.
4. **Orbits.** These operations split the 125 forms into the six orbits in the table. Verifier step [3] computes the orbits and checks that each one contains a certified form.

## The certificates

**The polynomial.** For any $\psi\in\mathbb C^{25}$,
$$P(\psi)=\sum_{u,v}|R(u,v)|^2,\qquad R(u,v)=\sum_x\psi_x\psi_{x+u+v}\overline{\psi_{x+u}\psi_{x+v}}.$$
To see this, write $\langle\psi,X^aZ^b\psi\rangle=\sum_y\overline{\psi_{y+a}}\psi_y\omega^{\langle b,y\rangle}$, up to a phase. Summing its fourth power over $b$ gives
$$25\sum_{x_1+x_2=x_3+x_4}\psi_{x_1}\psi_{x_2}\psi_{x_3+a}\psi_{x_4+a}\overline{\psi_{x_1+a}\psi_{x_2+a}\psi_{x_3}\psi_{x_4}}.$$
The substitution $(x_1,x_2,x_3,x_4,a)=(x,\,y+u,\,x+u,\,y,\,v)$ is a bijection onto the terms of $\sum_{u,v}R(u,v)\overline{R(u,v)}$, expanded over $x$ and $y$.

On $T_f$, $N(z)=\sum|z|^2=5\sum_t|g_t|^2$. So $p(g)=P(z)-\lambda N(z)^4$ is a polynomial in $g$ and $\bar g$, of degree 4 in each, with coefficients in $\mathbb Q(\omega)$.

**The identity.** Each file `certificates/twist_<f>.json.gz` gives a cubic form $f$, a level $\lambda\ge49/625$ and up to 75 blocks. Each block has a vector $m_b$ of monomials $g^A\bar g^B$ with $|A|+|B|=4$, a matrix $V_b$ and a Hermitian matrix $S_b$, all with entries in $\mathbb Q(\omega)$. Put
$$s(g)=\sum_b m_b(g)^*\,V_bS_bV_b^*\,m_b(g).$$
Let $G$ be the ten maps $g(t)\mapsto g(t+a)$ and $g(t)\mapsto\overline{g(a-t)}$, $a\in\mathbb F_5$. For each certificate, the verifier checks:

1. **Identity.** $10\,p(g)=\sum_{\tau\in G}s(\tau g)$, coefficient by coefficient.
2. **Positivity.** Every $S_b$ is positive definite. This uses an exact $LDL^*$ factorization, with each sign decided exactly in $\mathbb Q(\sqrt5)$.

So $s\ge0$ everywhere, hence $p\ge0$ on $\mathbb C^5$. The verifier also finds, exactly, the cubic-state rays where $P=\lambda$.

## How they were found

1. **Relaxation.** The maps $g(t)\mapsto\omega^{\alpha t+\beta t^2}g(t)$ act on $T_f$ as diagonal Clifford phases. So only balanced monomials appear in $p$: the holomorphic and antiholomorphic indices have the same sum and the same sum of squares mod 5. Each map in $G$ changes $z$ by a Clifford unitary, followed by complex conjugation for the second kind. With these symmetries, the degree-8 relaxation has 27 real variables and 75 blocks. Its values are $49/625$ for the first three classes and about $0.12$, $0.104$ and $1/3$ for the others (`solver/v2sdp_<f>.log`). They match the random searches.
2. **Face.** In the three tight classes, each optimal moment block has the same rank as the span of the cubic-state minimizers' monomial vectors (`solver/v2rank_<f>.log`). So the Gram matrices can be confined exactly to the orthogonal complement of that span. $V_b$ is a basis of it, found by exact elimination over $\mathbb Q(\omega)$. In the other classes $V_b$ is the identity and the level is set below the relaxation value.
3. **Dual.** On that face, Newton's method finds the analytic centre of the dual. Least-squares steps handle the two directions that no block sees in the class $(0,1,0)$.
4. **Rounding.** An element of $\mathbb Q(\omega)$ has four rational coordinates. A single complex value fixes only two of them. So each entry is rounded to match numerical solutions in both complex embeddings, $\omega\mapsto\omega$ and $\omega\mapsto\omega^2$. The exact minimum-norm correction that completes the identity was at most $2\times10^{-11}$. The smallest Gram eigenvalues were between 0.2 and 1.4 (`solver/twist_cert_<f>.log`).

## Checks

`verify_twist.py` uses the Python standard library for the proof and NumPy only for floating-point cross-checks. It implements $\mathbb Q(\omega)$ from scratch as $\mathbb Q[C_5]$ modulo $1+\omega+\dots+\omega^4$. This representation differs from the one in the solver code. For each certificate it does the following:

* rebuilds $p$ from $f$, and checks it against the Weyl-operator definition at random points
* checks the identity and positivity exactly
* lists the cubic-state rays with $P=\lambda$

Then it computes the orbits of the 125 forms and checks that every orbit is certified.

`controls_twist.py` shows that the checker rejects eight corrupted sets:

* one Gram entry changed by $10^{-30}$
* a block removed
* a level raised by $10^{-9}$
* a certificate relabelled with another cubic
* a Gram matrix negated
* an exact direction added that keeps the identity but makes a Gram matrix indefinite (caught only by positivity)
* a $V_b$ conjugated
* one certificate removed (caught only by the orbit check)

## Reproduction

    python3 verify_twist.py
    python3 controls_twist.py

The check takes about a minute and needs Python 3.10+ and NumPy. The controls take about 10 minutes. Expected output is in `verify_twist.log` and `controls_twist.log`. `solver/` holds the research code. `twist_cert.py` rebuilt all six certificates byte for byte in a clean directory. Verification does not depend on it.

## Limits

* Each subspace is 5-dimensional, inside a 25-dimensional space. Their union, even with all Clifford images, is a thin subset. The conjecture for general states remains open.
* Equality is proved at the listed rays, but those lists are not proved complete. In 300 random local searches per class, every run in the tight classes ended at a listed ray.
* The four-point formula for $P$ is derived above by hand. The verifier checks it in floating point.

## Provenance

Anthropic's Claude found the certificates, wrote the checker and drafted this note for FatManLean. No human peer review. An earlier version of this note (commit b31d91a) covered the class $(1,0,1)$ alone.
