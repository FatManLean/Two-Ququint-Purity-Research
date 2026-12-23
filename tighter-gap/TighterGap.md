# A tighter gap: 21/250 instead of 2/25

FatManLean · Research draft for review · 22 December 2026 · Supplement to [SupportGap.md](../SupportGap.md)

## Result

Notation, the family of states and the determinant test are those of [SupportGap.md](../SupportGap.md). This supplement replaces its cutoff $2/25$ by $21/250$ and its radius $1/48$ by $1/21$.

* If $k=25$ and $f$ is a polynomial of degree at most three whose cubic part passes the determinant test, $P=49/625=0.0784$.
* In every other case **$P>21/250=0.084$**.

**Almost sharp.** Take a cubic case and remove one coordinate. The purity is exactly $581/6912=0.08405\ldots$ when the homogeneous cubic has no projective root (160 cubics) and $2339/27648=0.08459\ldots$ when it has three (80 cubics). These values come from second_value.py in integer arithmetic. So the second-lowest value in the family lies in $(0.084,\,581/6912]$. This draft does not show that it equals $581/6912$.

**Continuous consequence.** For arbitrary unit $\psi$, if any state $z$ of the family in any Clifford basis has $\arccos|\langle z,\psi\rangle|\le1/21$, then $P(\psi)\ge49/625$, with equality only on the ray of a cubic case. The radius is in radians.

The inequality for arbitrary states remains open here. These neighborhoods do not cover the projective space.

## 1. The finite scan at the new cutoff

Sections 1 and 2 of SupportGap.md do not depend on the cutoff, apart from the treatment of small supports. Inequality (1) becomes
$$k^2+d^2/12+24E_L\le 21k^4/250.\tag{1'}$$
The baseline $k^2+d^2/12$ alone exceeds the right side for $k\le6$. At $k=6$ it is $111>108.864$. Supports 7 to 25 are scanned.

Multiplying (1') by 3000 gives the integer constant $3000k^2+250d^2-252k^4$, the two centered counts $125(24C_i-d)^2$ and weight 36000 times the multiplicity on each doubled histogram term. Comparisons in $\mathbb Z[\sqrt5]$ are exact as before.

Some grids with holes now pass the directional test. Each pass, with or without holes, is completed by restoring row constants. The global polynomials in $y$ of degree at most two remain symmetries with holes present, so $cy^3+ey^4$ again gives 25 completions. Each completion is tested with the full sum over all pairs of steps.

| Quantity | Count |
|---|---:|
| Profile orderings requiring a transverse scan | 342,821 |
| Directional tests, supports 7 to 25 | 21,291,642,250 |
| Directional passes | 788 |
| Directional passes with at least one hole | 20 |
| Completions examined | 19,700 |
| Completions at or below 21/250, all at 49/625 | 50 |

Two implementations give these counts. all84.cpp is the main verifier all.cpp with the changes above. It rebuilds the list of required orderings and checks each against the supplied list. scan84.cpp is the second scan independent_scan.cpp with the same changes and prints counts by support size. Both use the reduction of SupportGap.md, so their agreement checks the computation and not the reduction.

## 2. The radius

**Cubic rays.** Section 4 of SupportGap.md uses $\sum\ell^T\ell\succeq28I$. The program local32.py is local.py with 28 replaced by 32, and it passes for every passing cubic and nonzero $w$. The linear bound becomes $25\|L\|_O^2\ge64$. The angle bound $1/21$ gives $0\le t\le\tan(1/21)<0.0477$. The remaining estimates are unchanged, so it suffices that for $0<t\le0.0477$
$$\frac85-t(2\sqrt{50}+4)-2t^2\sqrt{50}-6t^3>\sqrt{2/25}\,(1+t^2)(2+5t).$$
The left side decreases in $t$ and the right side increases. At $t=0.0477$ they are $0.7017\ldots$ and $0.6345\ldots$.

**All other rays of the family.** Section 5 of SupportGap.md applies on the sublevel $P\le21/250$. There $D^2\le25\cdot\frac{21}{250}-\frac{25}{13}=\frac{23}{130}$ and
$$\|\dot A\|_2^2\le4\left(\frac{50}{26}+4\sqrt{\frac{23}{130}}\sqrt{1+\frac{24}{26}+\sqrt{\frac{552}{130}}}\right)<21.13<4.6^2.$$
A geodesic from such a ray to $P\le49/625$ has length at least
$$\frac{\sqrt{23/130}-\sqrt{12/325}}{4.6}>0.0496>\frac1{21}.$$

## 3. Reproduction

Use Linux with Python 3.10+, NumPy and g++ with C++17 and OpenMP. From this folder run

    sh run84.sh
    sh cross84.sh

The first takes about 30 minutes on two cores and the second about 20. Expected output is in proof84.log and scan84.log.

| File | Purpose |
|---|---|
| prepare84.py, all84.cpp, run84.sh, proof84.log | First implementation |
| prep84.py, scan84.cpp, cross84.sh, scan84.log | Second implementation |
| local32.py | Exact bound with 32 |
| second_value.py | Exact purity of a cubic with one coordinate removed |
| identity_checks.py | Floating-point check of the identities and constants in SupportGap.md |
| reduction_test.py | Applies explicit symmetries to random eligible grids and checks that each lands in the set scanned at cutoff 2/25 with the same directional score. Run `python3 reduction_test.py 20000 ..`. A run of 20,000 grids had no failures. |

The last two are diagnostics and are not part of the argument.

## 4. Provenance and status

Anthropic's Claude Opus 5.6 found the tighter cutoff and constant while reviewing this repository for FatManLean, then wrote the modified programs, ran them and drafted this supplement. No human peer review, formal Lean verification or claim of priority is made.
