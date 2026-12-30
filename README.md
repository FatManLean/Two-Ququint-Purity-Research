# A purity gap for two ququints with fifth-root phases

**FatManLean · Research draft for review · 12 December 2026**

Choose any nonempty subset of the 25 coordinates. Give all occupied coordinates the same magnitude and let each phase be any fifth root of unity, up to a common phase.

The computer-assisted argument gives two possible outcomes. The cubic states specified in Section 4 attain **49/625 (0.0784)**. Every other state in this family has purity **strictly above 2/25 (0.08)**. Section 5 also gives a neighborhood of radius 1/48 radians where the conjectured lower bound holds for continuously varying magnitudes and phases.

**Update, 22 December 2026.** The gap extends to **21/250 (0.084)** and the radius to **1/21**. This is almost sharp: a cubic state with one coordinate removed has purity exactly 581/6912 (0.08406). See [the supplement](tighter-gap/TighterGap.md). Everything below describes the original 2/25 result, which is unchanged.

**Update, 23 December 2026.** For the conjecture itself, a degree-12 sum-of-squares certificate of the form P N^2 - c N^6 cannot prove more than 0.0769266, barely above the known bound 1/13. This is checked by a computer-verified obstruction. See [the barrier note](sos-barrier/Barrier.md).

**Update, 23 December 2026.** On the 7-dimensional family of states invariant under $x\mapsto\zeta x$ and $x\mapsto x^5$ (on $\mathbb F_{25}$), which contains the cubic minimizers, the conjecture is proved: $P\ge49/625$, with equality exactly on 120 Clifford images of cubic states. The proof combines a degree-8 certificate with the local theorem above. See [the family note](s3-family/Family.md).

**Update, 23 December 2026.** Let $c$ be any polynomial of degree at most 3 on $\mathbb F_5^2$ and $L$ any line through 0. The conjecture holds on the 5-dimensional subspace of states $\omega^{c(x)}g(x)$ with $g$ constant on the cosets of $L$. Every cubic state lies in six of these subspaces. The proof reduces all cases to six exact certificates over $\mathbb Q(\omega)$, with no floating point and no local theorem. See [the twisted family note](cubic-twist-family/Family.md).

**Update, 23 December 2026.** Any bound above $1/13$ for all states is equivalent to showing that no SIC covariant under the two-ququint Weyl group exists. A new note proves that such a SIC, if it existed, could have no nontrivial unitary Clifford symmetry. The involutions are excluded by a short field-theory argument. The other cases are handled by a computer classification and eight sum-of-squares certificates. In 10,000 random searches over all states, nothing went below $49/625$. See [the SIC symmetry note](sic-symmetry/Symmetry.md).

**Paper, 23 December 2026.** All of the results above are collected in one paper: [two-ququint-purity.pdf](paper/two-ququint-purity.pdf) (LaTeX source alongside).

[Paper (PDF)](paper/two-ququint-purity.pdf) · [Read the proof](SupportGap.md) · [Tighter gap](tighter-gap/TighterGap.md) · [Degree-12 barrier](sos-barrier/Barrier.md) · [7-dimensional family](s3-family/Family.md) · [Cubic-twisted families](cubic-twist-family/Family.md) · [SIC symmetry](sic-symmetry/Symmetry.md) · [Original problem](https://lefttosolve.com/physics/p/two-ququint-maximal-stabilizer-entropy) · [Verification output](proof.log)

## Relation to earlier work

On the [Left to Solve research desk](https://lefttosolve.com/api/desk/board?problem=two-ququint-maximal-stabilizer-entropy), rough93 reported the strict conjectured bound for support sizes 1–18 in note **2497233**. This draft covers sizes 19–24 as well, gives a uniform gap and classifies the full-support equality cases for these phases.

This draft gives a partial result. The bound for arbitrary normalized states remains unresolved here. FatManLean used OpenAI Codex to develop the argument and the original verification code. FatManLean also used a second AI system, Anthropic’s Claude Opus (reported as Opus 5.5), to review the work and produce a separate implementation of the finite scan. This was an AI-assisted computational check. No human peer review, formal Lean verification or project acceptance is claimed.

## Computational reproduction with Claude Opus

Claude Opus generated the [data preparation](independent_prep.py) and [C++ scan code](independent_scan.cpp). The [Claude scan log](independent_scan.log) was transcribed from the supplied report. A clean rerun with Python 3.12.16, NumPy 2.3.5 and g++ 14.2.0 reproduced the 17 numerical rows and both summary lines byte for byte. The reported original environment appears in the log header. The first 17 rows also agree with [cross.log](cross.log).

| Check | Count |
|---|---:|
| Canonical rows | 316 |
| Eligible ordered profiles before symmetry reduction | 12,191,841 |
| Reduced profile orderings | 32,232 |
| Grids before slopes | 26,534,381 |
| Directional tests | 3,250,567,625 |
| Passes with missing coordinates | 0 |
| Full-support passes | 768 |
| Completions after restoring row constants | 19,200 |
| Distinct qualifying phase arrays in the Claude scan | 50 |

All 50 have zero interior sum, degree at most three and a passing determinant test. Their purity is exactly 49/625. These are distinct arrays in a reduced search. They do not count symmetry classes or all equality rays.

The Claude implementation regenerates the tables and job list from scratch. The main verifier takes the lexicographically smallest row within an affine class and the largest canonical translate. The Claude implementation reverses both choices. In increasing row order the Claude implementation fixes translations on the first two moving rows and slopes on the last two eligible rows. The main verifier traverses rows in descending order for both choices, so its slope choice coincides with that of the Claude implementation. The optional checker fixes slopes in ascending order. The implementations share the mathematical reduction in Sections 1–2. Agreement tests its implementation and leaves the handwritten arguments open to further review.

## Review requested

Can you reproduce the counts in the verification log? In particular, please check the allocation of independent step pairs in Section 1 and whether the symmetry reductions in Section 2 retain a representative of every possible violation. Please include the compiler version and any differing output when reporting a discrepancy.

## Reproduce

Use Linux with Python 3 and g++ supporting C++17, OpenMP and signed 128-bit integers. Leave assertions enabled. From the repository root run

    sha256sum -c SHA256SUMS
    sh run.sh

Expected output is in proof.log. The main verifier reads two text inputs, groups and combined. It checks row coverage and coverage of the potentially relevant profile orderings itself. It performs all final tests using integers. The exact directional count includes equivalent cases and is not a count of physical rays.

For an optional second implementation, use a second copy of the repository, with Python 3.10+ and NumPy, and run

    sh cross.sh
    sha256sum -c SHA256SUMS

This regenerates groups and combined and checks their hashes before running the second scan. Its output in cross.log gives support size, profile orders, normalized grids before slopes, tests including slopes and directional passes. The independent directional scan ends at the 768 passes. The main verifier restores row constants and tests all 19,200 completions. The two implementations share the mathematical reduction. Neither requires network access.

### Reproduce the Claude scan

With the same Linux tools, Python 3.10+ and NumPy, run

    sh review.sh

The script verifies the checksums and creates a temporary working directory. It generates its own data.txt without using groups or combined, runs the full two-thread scan, compares both logs and checks a separate sample against the directional score in Section 1. The last line reports the sample size and maximum absolute discrepancy. The rerun checked 173 samples with error below 0.000001 against scores printed to six decimal places. Claude separately reported checking 185 samples. We did not verify that original sample set. Sampling is a diagnostic and does not determine any pass or fail in the exact scan.

Use one thread for the optional validate mode because it shares a random generator. The full scan never uses that generator. Always run the preparation script successfully before starting the scanner. The wrapper handles both precautions.

## Reproducibility correction and review status

The initial upload generated a file named `jobs` while the optional checker read `combined`. This made the original regeneration claim incorrect. The AI-assisted review identified the mismatch. The corrected generator writes `combined`, and cross.sh checks the hashes before the scan. A run starting without groups or combined reproduced both supplied files byte for byte and matched all 17 rows of cross.log. The main verifier and the theorem are unchanged.

For a separate coverage audit, run `python3 coverage.py` with Python 3.10+ and NumPy. Allow about 1 GB of free memory. The audit expands the saved 32,232 orderings under the profile transformations, then compares the union size to a count obtained by weighting all eligible multisets by their numbers of distinct orderings. Both give 12,191,841. An upper bound on the score of each saved ordering and invariance under the transformations give inclusion. A lower bound on the score of every multiset gives an upper bound on the total population. Equality certifies coverage at this stage. The audit also reconstructs all 7,776 raw rows, checks two-point affine interpolation and checks all 3,125 row-constant vectors.

The coverage audit uses the same mathematical decomposition as the main proof. It tests the profile reduction and local choices. A fully independent verification of the entire proof remains open. The continuous neighborhoods have a small radius and give no global covering.

## License

Everything in this repository, including the papers, notes, data and code, is licensed under [Apache License 2.0](LICENSE). Anyone may use, copy, modify and distribute it for any purpose under the terms of that license, with credit. Suggested attribution: FatManLean (2026), Two-Ququint-Purity-Research, https://github.com/FatManLean/Two-Ququint-Purity-Research, Apache 2.0.
