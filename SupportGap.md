# A gap above cubic purity for every support over fifth-root phases

FatManLean · Research draft for review · 12 December 2026 · Mathematical argument and original code developed with OpenAI Codex · Additional computational check with Claude Opus

## Result

Use the [Left to Solve question](https://lefttosolve.com/physics/p/two-ququint-maximal-stabilizer-entropy) and [Knipfer et al., Eq. 59](https://arxiv.org/abs/2607.07197). Let $V=\mathbb F_5^2$ and $\omega=e^{2\pi i/5}$. Choose any nonempty support $S\subseteq V$ of size $k$ and **any** function $f:S\to\mathbb F_5$. Put
$$z(x)=k^{-1/2}\mathbf1_S(x)\omega^{f(x)},$$
with zero entries interpreted as zero without evaluating $f$. For the two-ququint stabilizer purity $P=25^{-1}\sum_a|\langle z,W_a z\rangle|^4$, our computer-assisted result is a dichotomy.

* If $k=25$ and $f$ is a polynomial of degree at most three whose homogeneous cubic part passes the determinant test below, $P=49/625$.
* In every other case **$P>2/25$**.

This gives an empty interval of length $1/625$ above the conjectured minimum throughout a class of $(6^{25}-1)/5=5,686,057,605,985,940,275$ rays in a fixed basis. In particular, a single missing coordinate rules out equality for this alphabet. The same holds after a Clifford change of basis. There are 750,000 equality rays in the original list, counted before identifying any Clifford equivalents.

**Continuous consequence.** For arbitrary unit $\psi$, if any such $z$ in any Clifford basis has
$$\arccos|\langle z,\psi\rangle|\le1/48,$$
then $P(\psi)\ge49/625$, with equality only on the ray of a cubic case. In this consequence both magnitudes and phases may vary. The radius is in radians.

The unrestricted inequality remains open here. A separate implementation generated using Anthropic’s Claude Opus reproduced the finite scan under the same mathematical reduction. This agreement checks the computation. It does not establish the completeness of the reduction or constitute human peer review. See the [reproduction notes](README.md). No priority, formal Lean verification or project acceptance is claimed. On the [Left to Solve research desk](https://lefttosolve.com/api/desk/board?problem=two-ququint-maximal-stabilizer-entropy), rough93 reported a strict bound above $49/625$ for support sizes 1–18 in note **2497233** (12 December 2026, compute jobs 1115–1118). That work uses line profiles to control collinear pairs and lists sizes 19–24 as open. Here the directional score also includes contributions from independent step pairs. Restoring row constants at the end allows a check of all full-support candidates below or at the stronger cutoff $2/25$.

The community desk's [problem page](https://lefttosolve.com/physics/p/two-ququint-maximal-stabilizer-entropy) includes related work. In particular, note 2491625 treats a different alphabet, real signs on arbitrary supports. Note 2427495 motivates the punctured case. The local argument below builds on the [trace-cubic stability method in desk note 2426907](https://gist.github.com/Magicalliuning/ab0713ac484f80f848d7eac739ec8abb/1fa926a9d6a4a026cdb584307361c9eb5c319b05). The new finite check here does not require any prior certificate.

## 1. Splitting the objective into six directional scores

Let $F=\sqrt k\,z$. Define
$$R(u,v)=\sum_x F(x)F(x+u+v)\overline{F(x+u)F(x+v)},\qquad C_u=|S\cap(S-u)|.$$
Fourier Parseval applied to the autocorrelation of each row $F(x+u)\overline{F(x)}$ gives
$$k^4P=k^2+2\sum_{u\ne0} C_u^2+\sum_{u,v\ne0}|R(u,v)|^2.$$
The last sum requires both steps nonzero. Swapping steps preserves $R$, and reversing either one conjugates it. Let $d=k(k-1)$ and $\mu=d/24$, the average of $C_u$ off zero.

For a direction $L$ (a one-dimensional subspace), take coordinates with $L$ horizontal. Write $1,2$ for horizontal steps $(1,0),(2,0)$. Define
$$
E_L=\sum_{i=1,2}(C_i-\mu)^2+
 |R(1,1)|^2+2|R(1,2)|^2+|R(2,2)|^2+
 \sum_{i=1,2}\sum_{t=1,2}\sum_{s=0}^4 |R(i,(s,t))|^2.
$$
This definition is intrinsic. Each pair of parallel steps is charged in full to its direction. Each independent pair is split equally between its two directions. Accounting for the signs of both steps gives
$$ k^4P=k^2+d^2/12+4\sum_L E_L.$$
Consequently a state of purity at most $2/25$ must have a direction with
$$ k^2+d^2/12+24E_L\le 2k^4/25. \tag{1}$$
This averaging is essential. We do not assume the six scores are equal. For $k\le7$ the baseline alone rules out (1) by direct substitution. For $k=8$, the 24 intersection counts sum to 56, so their sum of squares is at least $16\cdot4+8\cdot9=136$. Thus $k^4P\ge336>2k^4/25$.

## 2. Why a finite directional test is practical

An invertible linear relabeling takes a witness direction to the horizontal one. In each row retain its support and exponents modulo adding a row-specific affine function $m_y x+b_y$. The row **profile** consists of its occupied count, three five-bin histograms of the second differences at step pairs $(1,1),(1,2),(2,2)$ on occupied rectangles, and its two horizontal intersection counts. Profiles add, and each of the first three squared correlations is the squared modulus of the summed histogram evaluated at $\omega$. The profile is independent of the omitted affine function.

The verifier checks all $6^5$ raw rows against the supplied normalized row lists. There are 55 profiles. It enumerates multisets of five profiles, discarding those already too large in (1) with the last nonnegative sum omitted. To handle equivalences it uses the following operations.

1. Apply the same horizontal dilation to every row, optionally conjugate all phases and add a common quadratic $q x^2$. The first operation permutes the horizontal labels up to signs. Conjugation preserves absolute values. A quadratic adds a constant to each second difference. The verifier checks that each operation acts on the profiles independently of the representative and horizontal translation. A lexicographically least multiset in each orbit survives.
2. For surviving multisets consider **all** orderings, then retain a least ordering under $y\mapsto ay+b$, $a\ne0$. Arbitrary permutations of rows are not a symmetry of the transverse test. This is why the orderings must be restored.
3. The shear and translation $x\mapsto x+ay+b$ can prescribe the translations at two distinct rows independently. For the first two rows in the chosen traversal with nontrivial translation orbits modulo row affine functions, fix one representative each. The verifier tests orbit sizes and their constancy within each profile. Other rows run over the full normalized list.
4. A global quadratic $x(ay+b)$ can set the two slopes of any two rows containing at least two occupied points to zero. A singleton needs only a constant. Vary the remaining slopes through all five values. The shear normalization in step 3 can come first because the row affine terms it introduces are restored here.
5. Arbitrary row constants cancel from every rectangle with one horizontal step. Thus the directional test is exact without searching them. This cancellation is used **only** for (1). If a full-support grid survives, restore all row constants modulo a global polynomial in $y$ of degree at most two. Every remaining choice has a representative $cy^3+ey^4$, giving 25 tests.

For **every** profile ordering required by steps 1 and 2, the exact checker demands membership in the supplied file combined. The data files are not trusted as exhaustive. The checker then visits every required grid from steps 3 and 4, evaluating transverse rectangles until the lower bound exceeds the cutoff or all terms have been included. There are no directional survivors with holes. A full-support survivor is checked against the original rectangle sum with row constants restored. The axis contribution in this case is $49\cdot625$, leaving $625$ for the sum of interior squared correlations at the cutoff. Any sum at most 625 must pass a check that it is exactly zero and that the unique reduced exponent polynomial has total degree at most three. The polynomial check uses Lagrange interpolation, with point basis $1-(X-x)^4$ in one variable.

## 3. Exact arithmetic and reproduction

For histogram $h$ write $n_j=\sum_i h_i h_{i+j}$ (cyclic indices). Then
$$2|\textstyle\sum_i h_i\omega^i|^2=2n_0-n_1-n_2+(n_1-n_2)\sqrt5.$$
The main checker all.cpp tests the sign of $a+b\sqrt5$ by signs and exact squared comparisons. It multiplies (1) after subtraction of the right side by 600. Thus the initial constant is $600k^2+50d^2-48k^4$, the two centered counts add $25(24C_i-d)^2$ each and the doubled histogram terms have weight 7200 times their multiplicity. Counts are at most 25. Even counting 24 weighted histograms with coefficients bounded by 2500 before weighting gives magnitudes below $10^9$ including the scalar terms. The comparisons use 128-bit products. All histogram arithmetic and coordinate products fit 32-bit signed integers.

Run **sh run.sh** with Python 3, a C++17 compiler supporting OpenMP and signed 128-bit integers, and assertions enabled. Files groups and combined are inputs. The supplied proof.log records a complete run. The optional **sh cross.sh** uses NumPy, regenerates both input files and runs a second implementation. Run that in a separate copy. It uses the opposite translation representatives and gauge order, precomputed horizontal differences and a lower enclosure using $2236067/10^6<\sqrt5<2236069/10^6$. The final column counts directional passes. This independent implementation of the directional scan shares the profile definitions. The main proof needs only run.sh and the mathematical argument.

| Quantity | Count |
|---|---:|
| Profile orderings requiring a transverse scan | 32,232 |
| Directional tests, all supports | 3,250,567,625 |
| Tests with at least one hole | 3,198,079,375 |
| Directional passes with at least one hole | 0 |
| Full-support directional passes | 768 |
| Completions examined after restoring row constants | 19,200 |
| Completions meeting the cutoff, all at equality | 50 |

These are counts in the reduced search with possible duplicate orbit representatives. The number 50 does not count inequivalent states.

## 4. The equality test and the continuous cubic neighborhood

Write $H(x,y)=Ax^3+Bx^2y+Cxy^2+Dy^3$. For a step $u=(i,j)$ define
$$ B_u=\begin{pmatrix}6Ai+2Bj&2Bi+2Cj\\2Bi+2Cj&2Ci+6Dj\end{pmatrix}.$$
The second difference of $H$ at steps $u,v$ has linear coefficient $B_u v$. Thus the non-axis correlations vanish exactly when $\det B_u\ne0$ for every nonzero $u$, by character orthogonality. The 625 homogeneous cubics are checked directly. There are 240 passing, each with $5^5$ choices for lower coefficients ignoring a constant. Conversely every cubic passing this test attains the claimed value. Affine relabelings, conjugation and addition of quadratic phases preserve the degree bound and equality.

To verify a continuous neighborhood, take a passing normalized cubic $c$ and write
$\psi=(c+th)/\sqrt{1+t^2}$ with $h$ unit orthogonal to $c$. The angle bound implies $0\le t\le1/45$ by the elementary sine and cosine bounds. Put $\chi_a(z)=\langle z,W_a z\rangle$, $A_a(z)=|\chi_a(z)|^2$. Let $O$ be the labels with nonzero translation, $Z$ the nonidentity diagonal labels. For $c$, $A=1/25$ on $O$ and zero on $Z$ by the vanishing correlations. Weyl Parseval gives
$$25(P(\psi)-49/625)=\|A(\psi)-A(c)\|^2-\frac2{25}\sum_Z A_a(\psi).$$
Write $a=\chi(c)$, $H'=\chi(h)$, $T=\langle c,W h\rangle+\langle h,W c\rangle$ entrywise and $L=2\Re(\bar a T)$. The linear bound needed is
$$25\|L\|_O^2\ge56.$$

Here is the check. Expand $h/c=\sum_{w\ne0}b_w\omega^{w\cdot x}$ so $\sum|b_w|^2=1$. Use rectangle centers, with unbarred corners at $\pm p$, barred at $\pm q$ relative to the center, $p=(u+v)/2$, $q=(u-v)/2$. In the first variation of the rectangle, the cubic phase has frequency $B_uv$ and a constant phase factor. Thus the first variation is, up to phase, $1/25$ times
$$\ell(b_w,\overline{b_{-w}})^T,\quad
 w=-B_uv,\quad \ell=(2\cos(2\pi w\cdot p/5),2\cos(2\pi w\cdot q/5)).$$
At $v=0$ it is zero by orthogonality. For each $u$ the squared overlap row is the unnormalized Fourier transform of the rectangles, up to relabeling. Parseval therefore gives $25\|L\|_O^2=\sum_{u,v\ne0}|\ell(b_w,\overline{b_{-w}})^T|^2$. The program local.py checks $\sum_{(u,v): -B_uv=w}\ell^T\ell\succeq28I$ for every passing cubic and nonzero $w$ using integer pairs for $\mathbb Z[(1+\sqrt5)/2]$. This proves the bound.

For completeness $\|T\|_2=\sqrt{50}$ by operator Parseval, $\|T\|_\infty\le2$ and $\|T\|_Z\le2$ by diagonal Fourier Parseval and flatness. Also $\|H'\|_2=5$ and $\|H'\|_\infty\le1$. Expand $|a+tT+t^2H'|^2-(1+t^2)^2|a|^2$ on $O$. The triangle inequality bounds its norm below by
$$t\left(\frac{\sqrt{56}}5-t(2\sqrt{50}+4)-2t^2\sqrt{50}-6t^3\right)>t$$
for $0<t\le1/45$. The contribution to subtract, after taking a square root and multiplying by $(1+t^2)^2$, is at most
$$t\sqrt{2/25}(1+t^2)(2+5t)<t.$$
This proves strictness away from the cubic ray.

## 5. From a gap to unrestricted perturbations

Write $D(z)=\|(A_a(z)-1/26)_{a\ne0}\|_2=\sqrt{25P(z)-25/13}$ by Parseval. On $P\le2/25$ one has $D\le1/\sqrt{13}$. Along a unit-speed projective geodesic take the phase convention with derivative $h$ unit and orthogonal to $z$. Put $T=\dot\chi$. We have $\sum |T|^2=50$ and
$$\sum |T|^4\le16\sum_a A_a(z)A_a(h)
\le16(1+24/26+\sqrt{24/13}).$$
Indeed $(x+y)^4\le8(x^4+y^4)$ for nonnegative $x,y$. The cross-overlap identity
$\sum_a|\langle h,W_a z\rangle|^4=\sum_a A_a(z)A_a(h)$
follows by expanding the two projectors in the orthogonal Weyl basis. The squared cross-overlap as a function of the displacement is the character transform of the products of their Weyl coefficients divided by 25, so Parseval gives the identity. The last estimate uses Cauchy–Schwarz on nonidentity labels with $\sum_{a\ne0}A_a(h)^2\le24$.

Consequently
$$\|\dot A\|_2^2\le4\sum A_a(z)|T_a|^2\le4\left(\frac{50}{26}+\frac4{\sqrt{13}}\sqrt{1+24/26+\sqrt{24/13}}\right)<16.$$
The norm $D$ therefore changes at speed at most four on this sublevel. From any noncubic grid ray to $P\le49/625$, consider the geodesic segment after its last crossing of $P=2/25$. It must have length at least
$$\frac{\sqrt{1/13}-\sqrt{12/325}}4>\frac1{48}.$$
Together with Section 4 this proves the continuous result. It does not provide a covering of the entire projective space.
