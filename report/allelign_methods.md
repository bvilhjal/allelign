# Allelign: reading, aligning and checking genetic effects

Methods report, revision 5 · 23 December 2026 · Allelign 0.3.6 (example run at `d381d4b`)

## 1. What the aligned table means

We built Allelign to give genome-wide association study (GWAS) summary
statistics and polygenic-score (PGS)
weights a common interpretation before downstream analysis. The output pairs
each retained effect with a reference variant and expresses that effect for
the reference's counted allele, `a1`. This requires more than matching an rsID:
the location, genome build and allele orientation must agree as well.

For example, suppose a reference counts A at an A/G variant. A reported effect
of 0.2 per G becomes −0.2 per A, and a reported G frequency of 0.3 becomes an A
frequency of 0.7. A strand complement alone does not change the sign. We write
this transformation as equation (1):

$$
\beta_j^{\rm ref}=s_j\beta_j,\qquad
f_j^{\rm ref}=\begin{cases}f_j&s_j=+1,\\1-f_j&s_j=-1,\end{cases}
\tag{1}
$$

where $s_j$ is −1 when alignment exchanges the effect and other alleles, and
+1 otherwise; $f_j$ is the input effect-allele frequency. Standard errors and
sample sizes are unchanged by this exchange. The effect keeps its input units:
alignment does not standardise a per-allele effect or convert a log odds ratio
to the liability scale.

Figure 1 shows the GWAS workflow. PGS files use their own reader and the same
allele-matching rules; the GWAS sample-size and standard-error filters do not
apply to score weights.

![Figure 1. The reference determines the meaning of each aligned effect.](figures/method_outline.png)

**Figure 1. The reference determines the meaning of each aligned effect.**
The solid path shows the default GWAS alignment workflow. The dashed branch
shows optional checks using reference allele frequencies (AF), dosage
standard deviations (SD) or linkage disequilibrium (LD). `align --ld-screen`
adds the LD check. AF and SD checks require Python calls. Coverage is assessed
with or without the optional checks. This is a conceptual schematic.

## 2. From a file to reference-oriented effects

### Read the quantities the analysis needs

The reader maps file-specific columns to identifiers, coordinates, alleles,
effect, standard error (SE), effective sample size, effect-allele frequency
and imputation INFO. It converts odds ratios to log odds ratios and can
recover missing SE from the effect and p-value, including very small
p-values represented in log space. An additive-test filter removes covariate,
interaction and other unsupported association rows before quality control.
Those exclusions are counted in the parse log.

We keep effective N distinct from total N. For a single case-control study
with case and control counts $N_{\rm case}$ and $N_{\rm control}$, equation (2) gives the
usual balanced-design equivalent:

$$
N_{\rm eff}=\frac{4}{1/N_{\rm case}+1/N_{\rm control}}.\tag{2}
$$

For 2,000 cases and 8,000 controls this is 6,400. For a meta-analysis with
different case fractions, sum the cohort-specific effective sample sizes;
applying equation (2) to pooled counts can overstate the information [1].
Explicit sample-size arguments take precedence. Without overrides, a
recognised effective-N column precedes case/control columns, which precede a
total-N column. The COVID-HGI R7 column `all_inv_var_meta_effective` stores
the integer part of the sum of cohort effective sample sizes divided by four.
The reader multiplies that column by four and logs `parse_log["n_eff_scale"]`.
A supplied scalar N is used as given. Minor-allele frequency alone cannot
identify which allele the frequency counts.

### Filter rows, then establish variant identity

Table 1 distinguishes file checks from reference checks. File QC removes
invalid estimates and all copies of duplicate identifiers. For missing IDs,
including blanks, `.`, `-`, `NA`, `N/A`, `NULL`, `NaN`, `None` and the recognised
lowercase forms, it compares chromosome, position and allele pairs. Missing
effect-allele frequency (EAF) or INFO (NaN) skips its corresponding check.
Infinite EAF or INFO fails the corresponding check.

**Table 1. Defaults describe the checks when invoked.** `align` runs file QC
unless `--no-qc` is set. Its optional LD screen requires `--ld-screen`.

| Check | Default rule | Where it runs |
|---|---|---|
| Validity | Finite beta; finite SE > 0 and N > 0 | File QC |
| Duplicates | Remove every copy | File QC |
| Relative N | N ≥ 0.7 × median of finite positive N | File QC |
| MAF / INFO | MAF ≥ 0.01 and INFO ≥ 0.7. NaN skips, infinity fails | File QC |
| Ambiguous alleles | Drop strand-ambiguous pairs | Alignment |
| Dosage SD | Anchored ratio in [0.5, 2]; untestable rows drop | Explicit Python call |
| Frequency | Absolute gap ≤ 0.1; safety valve below | Explicit Python call |
| LD consistency | Window 1,000; threshold 29.72; four to 64 rounds | Python or CLI flag |

Alignment first locates a candidate by identifier and checks usable
coordinates. A known identifier with conflicting coordinates is unmatched.
An identifier at several loci needs coordinates to resolve it. A row whose
identifier is missing or absent from the reference can match by chromosome
and position.
It then compares alleles directly, swapped, complemented, and complemented
and swapped. Strand-ambiguous pairs, including A/T and C/G, are dropped by
default. Keeping ambiguous pairs assumes the reference strand and uses no
frequency rule to resolve orientation. Each reference variant can be claimed
once. Returned source and reference indices connect both tables.

Declare known builds. A GRCh37/GRCh38 mismatch can be lifted with UCSC
chains before matching. For large, poorly matched inputs, automatic
detection requires 20 distinct matching loci and twice as many matching
rows as the next hypothesis. The lift must yield at least 20 allele matches
and double the original count. Identifier re-anchoring instead adopts
reference coordinates for unambiguous identifiers.

## 3. What the checks support

Reference checks ask whether the aligned data agree with the panel used for
analysis. The dosage-SD comparison checks the joint consistency of effect,
SE, N and frequency [1]. Because phenotype units are often unknown, we anchor
its scale before comparing variants. The frequency check compares the same
counted allele in both sources. With at least 50 testable variants, if more
than 20% differ by over 0.1, it retains all rows and records why it suspended
filtering. We recommend investigating ancestry and frequency orientation in
that situation. Missing frequencies are retained as untested by this check;
the SD check instead drops untestable rows. The AF and SD thresholds are
fixed. With a matched panel of fewer than about 200 samples, frequency noise
can cause valid variants to fail, especially rare variants in the SD check.

The LD screen predicts each variant's z-score from neighbours in a random
half-window, using the DENTIST statistic [2]. It requires full-window
leave-one-out confirmation before dropping a candidate, and protects isolated
variants and private effects consistent with the supplied LD. Each window
loses at most one variant per round, and its neighbours are tested again
without it. After four rounds, a block still losing variants continues until
a round removes none, for up to 64 rounds. This is an
adaptation of the statistic; the published procedure's calibration does not
automatically apply. Supplement A gives the working equations.

Ancestry mismatch or imprecise LD estimates can make valid associations look
inconsistent. Even with matched LD the screen can remove valid variants near
a strong signal. For a block with maximum $|z|>30$, Allelign warns if it
drops a variant there or the known panel size is below 1,000. The warning
leaves the mask unchanged. Inspect the flagged region and check how the
result depends on the panel.

Coverage also needs an explicit denominator. For summary statistics, report
the retained fraction of the intended reference and inspect the coverage
diagnosis: sparse deposits, absent identifiers and build mismatch need
different responses. For PGS weights, also report the matched fraction of
squared input weights (Supplement A). That fraction describes retained
weight mass; it does not estimate retained predictive accuracy.

### Allele frequencies and imputed sample size

We simulated 12 null GWAS of 10,000 people at 2,000 independent variants. We
drew allele frequencies uniformly from 0.05 to 0.5, diploid genotypes under
Hardy–Weinberg equilibrium and an independent normal trait. Within each
replicate we held the regression SEs fixed and varied the source of the
frequencies used to impute $N$ (Supplement A).

**Table 2.** Imputed sample size in null GWAS. We calculated the median
ratio of imputed to true $N$ across variants in each replicate, then
averaged the 12 medians. The Monte Carlo SE measures uncertainty in that
mean.

| Source (people) | Mean ratio | Monte Carlo SE |
|---|---:|---:|
| Study (10,000) | 0.9804 | 0.0002 |
| Independent panel (503) | 0.9392 | 0.0009 |
| Independent panel (5,000) | 0.9683 | 0.0005 |

All variants had the same true sample size. Even using the study
frequencies, the upper-quantile anchor underestimated $N$ in this experiment
(Table 2). The shortfall was largest with the smaller panel. When the
per-variant sample sizes are known, keep them.

## Supplement A. Diagnostic equations and computational scope

### A.1. Dosage standard deviations

Let $f_j$ be the reference frequency of the counted allele, $b_j$ the aligned
effect, $u_j$ its SE, and $N_j$ the supplied effective sample size. Under the
working approximation used by the SD check [1], equation (3) compares an
implied dosage SD with its Hardy–Weinberg reference value:

$$
d_j=(N_j u_j^2+b_j^2)^{-1/2},\quad
r_j=\sqrt{2f_j(1-f_j)},\quad
c=\operatorname{median}_{j}(r_j/d_j),\quad
q_j=cd_j/r_j.\tag{3}
$$

The anchor uses finite, positive reference SDs and finite implied SDs. The
default keeps $q_j$ in [0.5, 2] and requires $r_j$ ≥ 0.05. Passing chromosome
labels allows separate autosomal and non-autosomal anchors, with a fallback
for small groups. This checks relative consistency; anchoring absorbs a
common scale error and therefore cannot establish absolute N or phenotype
scale. The alternative `rule="prive"` implements the asymmetric SD thresholds.

For `impute_n_eff`, we use the information proxy
$1 / \{u_j^2 2f_j(1-f_j)\}$, adapted from Privé et al. [1]. Prefer the GWAS's
own aligned EAF for $f_j$ when available. Sampling noise in a small panel can
inflate the anchor and lower imputed N.

Sort variants with a finite positive proxy by minor-allele frequency rounded
to 12 decimal places. With $m$ such variants, start with
$\max(1,\min(50,\lfloor m/10\rfloor))$ equal-count bins and keep each group
of tied frequencies in the bin of its first occurrence. The
anchor is the median of the bin-specific 99th percentiles. With fewer than
two populated bins, use the overall 99th percentile. Multiply each proxy by
the supplied N divided by the anchor and cap at the supplied N, which also
fills unusable estimates. Imputation requires at least one usable proxy.

If the SEs already reflect imputation uncertainty, leave `info` unset.
Otherwise, supplied finite nonnegative INFO multiplies the capped N. Clip
INFO above one to one and use N = 0 for INFO = 0. Missing, infinite or negative
INFO leaves N unchanged and is counted in `n_info_unusable`.

### A.2. LD residuals

Let $P$ denote predictor variants in one random half-window, $j$ a target in
the other half, $R$ their counted-allele LD correlation matrix and $z=b/u$.
The split-half statistic has the form in equation (4):

$$
\widehat z_j=R_{jP}R_{PP}^{+}z_P,\qquad
T_j=\frac{(z_j-\widehat z_j)^2}{1-R_{jP}R_{PP}^{+}R_{Pj}}.\tag{4}
$$

Here `+` denotes the eigenvalue-truncated inverse used in the implementation. All LD
entries must use the same counted alleles as the z-scores.
The denominator is floored at 10⁻⁶. A χ²₁ comparison is a working
approximation when the conditional Gaussian model and supplied LD are
adequate. The final mask also requires leave-one-out confirmation and the
neighbour/private-effect safeguards described in Section 3. If the
window's largest residual is a private effect, nothing in that window is
dropped, so a flipped allele near a strong signal can remain. Otherwise, if
several variants fail the leave-one-out check, the one with the largest
residual among those whose sign opposes $\sum_{k\ne j}R_{jk}z_k$ is considered
first, because a cluster of flipped alleles can make a correct neighbour look
worst.

If sample sizes differ within a window, equal effects have unequal z-scores.
The screen then puts $z_j\sqrt{\mathrm{median}(N)/N_j}$ in equation (4) and in
the leave-one-out check. The noise of these values still differs between
variants, so a valid variant whose N differs from that of close neighbours can
be dropped.

LD can be dense floating point, int8, low-rank, or supplied by a window
provider. The integer representation is `round(127 r)` in int8, with 127 on
the diagonal. Other integer dtypes are rejected.
The PLINK BED route forms LD for one block per worker. A block still needs quadratic
LD storage, and dense window eigensolves have cubic cost in window size.
Reducing either size saves resources but can omit useful neighbours. The
seed and block partition are part of the screen's configuration.

### A.3. PGS coverage and scale

For retained rows $M$ and input weights $w_j$, equation (5) defines the
reported squared-weight coverage:

$$
C_w=\frac{\sum_{j\in M}w_j^2}{\sum_{j\in\mathrm{input}}w_j^2}.\tag{5}
$$

Reference-prefiltered PGS rows remain in the denominator. The quantity ignores
LD and genotype variance. `harmonize_weights` preserves the input weight
scale; when exporting standardised LDpred3 weights to per-allele Catalog
weights, `write_pgs_scoring_file` divides by `SD_REF` and requires the genome
build and a fitted table with `AF_REF` and `SD_REF`. Incomplete PGS allele pairs are accepted only when the reference and
effect allele identify a unique variant and sign.

## Supplement B. Reproduce the checks and inspect a run

Follow `report/README.md` to rebuild the figure, evidence and PDF. In
`check_example.py` the direct, swapped and strand-complemented matches have
aligned effects 0.2, $-0.2$ and 0.2 and frequencies 0.3, 0.7 and 0.3. The
ambiguous pair, zero SE and position mismatch receive `ambiguous_alleles`,
`nonfinite` and `unmatched`.

The same script reproduces Table 2 with seeds 0 through 11, fits a separate
regression with an intercept at each variant and calls `impute_n_eff` with
default settings. The file [evidence/example.json](evidence/example.json)
records the software versions, source hashes and all 36 replicate medians.

For a real analysis, inspect the mapping, then align with declared builds:

```bash
allelign inspect gwas.tsv.gz
allelign align gwas.tsv.gz --reference ref.bim -o aligned.tsv.gz \
  --sumstats-build GRCh38 --reference-build GRCh37 \
  --status-out status.tsv --min-reference-coverage 0.1
```

The 0.1 coverage threshold illustrates a caller-selected requirement; it is
not a validated adequacy boundary. Add `--ld-screen --ld-keep eur_samples.txt`
only with the corresponding BED/FAM files and a suitable reference subset.
`align --ncores` defaults to 1.
Retain the JSON log, row statuses, reference identity, genome builds, sample
subset and any explicit diagnostic settings. A status of `kept` means no
invoked filter rejected that row. The status table covers rows retained by
the reader; parse-log counts account for earlier test-type exclusions.
The API guide and walkthrough give the complete interfaces and dialect rules.

## References

1. Privé F, Arbel J, Aschard H, Vilhjálmsson BJ. Identifying and correcting
   for misspecifications in GWAS summary statistics and polygenic scores.
   *HGG Advances* 3, 100136 (2022).
   https://doi.org/10.1016/j.xhgg.2022.100136
2. Chen W, Wu Y, Zheng Z, et al. Improved analyses of GWAS summary statistics
   by reducing data heterogeneity and errors. *Nature Communications* 12,
   7117 (2021). https://doi.org/10.1038/s41467-021-27438-7

Parts of the code and documentation were generated with AI assistance.
