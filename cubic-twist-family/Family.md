# The conjecture holds on a 5-dimensional twisted family, with an exact certificate

FatManLean · Research note, computer-assisted · 23 December 2026

## Result

Write two-ququint basis states as $|s,t\rangle$ with $s,t\in\mathbb F_5$, and let $\omega=e^{2\pi i/5}$. Let
$$f(s,t)=s^3+st^2+t^3,$$
which is irreducible over $\mathbb F_5$. Let $D_f$ be the diagonal unitary $D_f|s,t\rangle=\omega^{f(s,t)}|s,t\rangle$ and $|+\rangle=5^{-1/2}\sum_s|s\rangle$. Consider the 5-dimensional subspace
$$T=D_f\big(|+\rangle\otimes\mathbb C^5\big)=\{z:\ z(s,t)=\omega^{f(s,t)}g(t),\ g\in\mathbb C^5\}.$$

**Theorem (computer-assisted, exact).** Every unit vector $\psi\in T$ has stabilizer purity
$$P(\psi)\ge\frac{49}{625}.$$

Equality holds on the 75 rays $g(t)=\omega^{dt^3+\alpha t+\beta t^2}$ with $d\in\{0,3,4\}$ and $\alpha,\beta\in\mathbb F_5$. These are cubic states. Their cubic parts are $s^3+st^2+t^3$ and $s^3+st^2+4t^3$, both irreducible, and $s^3+st^2=s(s-2t)(s+2t)$, which splits. So $T$ contains conjectured minimizers of both kinds.

$P$ is invariant under Clifford unitaries and complex conjugation. So the bound also holds on every image $C\,T$ of $T$ under a Clifford unitary $C$.

The proof is a single identity checked in exact arithmetic over $\mathbb Q(\omega)$. Unlike [the 7-dimensional family](../s3-family/Family.md), it uses no floating-point error bounds and does not rely on the local theorem.

## Proof

**The polynomial.** For $\psi\in\mathbb C^{25}$ put
$$P(\psi)=\frac1{25}\sum_{a,b\in\mathbb F_5^2}|\langle\psi,X^aZ^b\psi\rangle|^4,\qquad R(u,v)=\sum_x\psi_x\psi_{x+u+v}\overline{\psi_{x+u}\psi_{x+v}}.$$
Then $P(\psi)=\sum_{u,v}|R(u,v)|^2$. To see this, write $\langle\psi,X^aZ^b\psi\rangle=\sum_y\overline{\psi_{y+a}}\psi_y\omega^{\langle b,y\rangle}$ up to a phase. Summing its fourth power over $b$ gives
$$25\sum_{x_1+x_2=x_3+x_4}\psi_{x_1}\psi_{x_2}\psi_{x_3+a}\psi_{x_4+a}\overline{\psi_{x_1+a}\psi_{x_2+a}\psi_{x_3}\psi_{x_4}}.$$
The substitution $(x_1,x_2,x_3,x_4,a)=(x,\,y+u,\,x+u,\,y,\,v)$ is a bijection onto the terms of $\sum_{u,v}R(u,v)\overline{R(u,v)}$, expanded over $x,y$.

On $T$, $N(z)=\sum|z|^2=5\sum_t|g_t|^2$. So $p(g)=P(z)-\frac{49}{625}N(z)^4$ is a polynomial in $g$ and $\bar g$, of degree 4 in each, with coefficients in $\mathbb Z[\omega]$.

**The certificate.** `certificate_twist.json.gz` lists 55 blocks. Each block has a vector $m_b$ of monomials $g^A\bar g^B$ with $|A|+|B|=4$, a matrix $V_b$ and a Hermitian matrix $S_b$, all with entries in $\mathbb Q(\omega)$. Put
$$s(g)=\sum_b m_b(g)^*\,V_bS_bV_b^*\,m_b(g).$$
Let $G$ be the ten maps $g(t)\mapsto g(t+a)$ and $g(t)\mapsto\overline{g(a-t)}$, $a\in\mathbb F_5$. The verifier checks:

1. **Identity.** $10\,p(g)=\sum_{\tau\in G}s(\tau g)$, coefficient by coefficient, on all 200 monomials that occur.
2. **Positivity.** Every $S_b$ is positive definite. This uses an exact $LDL^*$ factorization, with each sign decided exactly in $\mathbb Q(\sqrt5)$.

So $s\ge0$ everywhere, hence $p\ge0$ on $\mathbb C^5$. The equality cases are checked exactly as well.

## How it was found

1. **Relaxation.** The maps $g(t)\mapsto\omega^{\alpha t+\beta t^2}g(t)$ act on $T$ as diagonal Clifford phases. So only balanced monomials appear in $p$: the holomorphic and antiholomorphic indices have the same sum and the same sum of squares mod 5. The maps in $G$ are also symmetries: each changes $z$ by a Clifford unitary, followed by complex conjugation for the second kind. Reduced this way, the degree-8 relaxation has 27 real variables and 75 blocks. Its value is $0.0784000000019863$ (`solver/v2sdp_1011_4.log`).
2. **Face.** At the optimum, each moment block has the same rank as the span of the 75 minimizers' monomial vectors (`solver/v2rank.log`). So the Gram matrices can be confined exactly to the orthogonal complement of that span. $V_b$ is a basis of it, found by exact elimination over $\mathbb Q(\omega)$.
3. **Dual.** On that face, Newton's method finds the analytic centre (`solver/dual_face.log`). In the certificate's scaling, the smallest eigenvalue of any Gram matrix is 0.206.
4. **Rounding.** An element of $\mathbb Q(\omega)$ has four rational coordinates. A single complex value fixes only two of them. Rounding in one complex embedding left an error of order 1 in the conjugate embedding $\omega\mapsto\omega^2$, so the exact correction came out large. Each entry was therefore rounded to match numerical solutions in both embeddings. The exact minimum-norm correction was then $3\times10^{-12}$, far below 0.206 (`solver/round2_v2.log`).

## Checks

`verify_twist.py` is standalone. It uses the Python standard library, plus NumPy for two floating-point cross-checks that the proof does not use. It implements $\mathbb Q(\omega)$ from scratch as $\mathbb Q[C_5]$ modulo $1+\omega+\dots+\omega^4$, a different representation from the solver code. It does the following:

* rebuilds $p$ from $f$, and checks it against the Weyl-operator definition at random points
* checks exactly that $P=49/625$ at the 75 rays
* checks that every $S_b$ is positive definite
* checks the identity

`controls_twist.py` shows that the checker rejects seven corrupted certificates:

* one Gram entry changed by $10^{-30}$
* a block removed
* $\lambda$ raised by $10^{-9}$
* the certificate reused for the split cubic $(0,1,0,1)$
* a Gram matrix negated
* a $V_b$ conjugated
* an exact direction added that keeps the identity true but makes a Gram matrix indefinite (caught only by the positivity check)

## Reproduction

    python3 verify_twist.py
    python3 controls_twist.py

The check takes about 10 seconds and needs Python 3.10+ and NumPy. Expected output is in `verify_twist.log` and `controls_twist.log`. `solver/` holds the research code. Run in order, it reproduced the certificate byte for byte in about 50 seconds. Verification does not depend on it.

## Limits

* $T$ is a 5-dimensional subspace of a 25-dimensional space. The conjecture for general states remains open.
* Equality is proved at the 75 rays, but the list is not proved complete. In 500 random local searches on $T$, every run ended at one of the 75, and all 75 were found (`solver/search_twist.log`).
* The four-point formula for $P$ is derived above by hand. The verifier checks it in floating point.

## Provenance

Anthropic's Claude found the certificate, wrote the checker and drafted this note for FatManLean. No human peer review.
