# allelign

[![CI](https://github.com/bvilhjal/allelign/actions/workflows/ci.yml/badge.svg)](https://github.com/bvilhjal/allelign/actions/workflows/ci.yml)

Read, align and quality-control GWAS summary statistics and PGS effect sizes.

Every method in this family starts the same way: parse a summary-statistics file in one of many dialects, get the effect alleles right against a reference, and catch bad input before it turns into a confident wrong number. allelign does those steps once, for all of them. It is extracted from ldpred3, plus the PGS Catalog reader from multipgs and the long-range LD table from bipred. The consumer tests verify that ldpred3's imports resolve to the corresponding allelign functions.

NumPy is the only dependency. Optional extras (`[fast]`) provide Numba for faster parsing of large files and SciPy for float32 eigensolves in the LD screen.

## Install

From PyPI:

```bash
pip install "allelign[fast]"
```

From GitHub, or a sibling checkout as with the rest of the family:

```bash
pip install "allelign[fast] @ git+https://github.com/bvilhjal/allelign.git"
pip install -e "../allelign[fast]"
```

This guide describes version 0.3.7. Use the source checkout if the installed
version is older. The [methods report](report/allelign_methods.pdf) explains
the alignment rules, diagnostic limits and worked examples. Its
[reproduction instructions](report/README.md) include the source data.

## Quick start

Start with summary statistics and a reference on the same genome build.

```python
import allelign as al

ss = al.read_sumstats("gwas.tsv.gz")                  # any common dialect
keep, qc_log = al.qc_sumstats(ss)                     # validity, duplicates, N, MAF, INFO
ref = al.read_bim("reference.bim").freeze()           # or read_pvar, or al.Variants(...)
h = al.harmonize(ss.subset(keep), ref)                # beta now counts ref.a1
print(al.coverage_message(al.reference_coverage(ss.subset(keep), ref, h)) or "coverage ok")
```

For optional reference checks, use the `reference.bed`, `.bim` and `.fam` from
the same PLINK fileset. Supply `eur_samples.txt` with one IID or one `FID IID`
pair per line for the reference samples matching the GWAS ancestry. For a
small example, compute the reference A1 frequencies from the nonmissing allele
counts at matched variants. For a large panel, compute those frequencies in
blocks or supply precomputed frequencies in the same variant and allele order.

```python
import numpy as np
from allelign.genotypes import read_sample_list

samples = read_sample_list("eur_samples.txt")
bed = al.Bed("reference.bed", variants=ref, samples=samples)
counts = bed.read(h.var_index)
called = counts >= 0
n_called = called.sum(axis=0)
af_aligned = np.divide(counts.sum(axis=0, where=called), 2 * n_called,
                       out=np.full(len(h), np.nan), where=n_called > 0)
sd_keep, sd_log, _ = al.sd_consistency_mask(h.beta, h.se, h.n_eff, af_aligned)

# The LD screen reads the reference genotypes one block at a time.
ld_keep = al.ld_consistency_screen_genotypes(
    bed, h.var_index, h.beta / h.se, n_eff=h.n_eff)
```

The LD screen can flag valid associations in regions with strong signals,
especially with a small reference panel. See the [limits in the guide](docs/guide.md#ld-consistency-screen).

For PGS effect sizes, align the scoring file to the same reference:

```python
score = al.read_scoring_file("PGS000001_hmPOS_GRCh37.txt.gz")
w = al.harmonize_weights(score, ref)                  # also aligns AF, reports matched weight mass
```

File QC, harmonisation, SD and frequency filters can stamp a per-row status array (`al.new_status(len(ss))`, passed as `status=`). The LD screen returns a mask; `align --status-out` also records its drops. See the guide for mapping statuses between input and aligned rows.

## Command line

```bash
allelign inspect gwas.tsv.gz
allelign clean gwas.tsv.gz -o clean.tsv.gz --status-out status.tsv
allelign align gwas.tsv.gz --reference ref.bim -o aligned.tsv.gz --sumstats-build GRCh38 --reference-build GRCh37   # lifted over
allelign align gwas.tsv.gz --reference ref.bim -o aligned.tsv.gz --ld-screen --ld-keep eur_samples.txt --status-out status.tsv
allelign pgs-export prs.weights.tsv -o PGS_my.txt --genome-build GRCh37
allelign download GCST91000728 -o gwas.h.tsv.gz          # GWAS Catalog; other providers below
allelign download GCST91000728 -o gwas.h.tsv.gz --keep-ids ref.bim
allelign download PGS000337 -o score.txt.gz --dry-run
allelign download GCST006630                             # into the cache; prints its path
allelign align GCST006630 --reference ref.bim -o aligned.tsv.gz --sumstats-build GRCh37 --reference-build GRCh37
```

`clean` and `align` write `<out>.log.json` with parse and QC records. `align`
adds harmonisation and coverage records. `inspect` prints JSON to standard
output. `pgs-export` takes weights with `AF_REF` and `SD_REF` and writes the
scoring file. `download` writes `<out>.meta.json` by default with the URL,
SHA-256 and filter counts. `download --dry-run` prints the plan.

`align --ncores` defaults to 1. For `download --keep-ids`, provide a `.bim`,
`.pvar`, or text file with one variant ID per line.

## What it covers

- **Reading.** ldpred3's alias table and dialect rules (SAIGE, BOLT, METAL, GWAS-SSF, PGC), OR to log-OR, SE recovered from p without underflow. allelign adds:
  - PLINK2 `A1` against `REF`/`ALT` or `OMITTED`;
  - REGENIE `GENPOS` and `LOG10P`;
  - GWAS Catalog `hm_` columns as one consistent set;
  - PGC `FRQ_U_*`;
  - Neale `chr:pos:ref:alt`;
  - FinnGen;
  - effective N from case and control counts.
- **Downloading.** `allelign download` fetches a published study by reference (GWAS Catalog, PGS Catalog, FinnGen, COVID-HGI, GBMI, eQTL Catalogue), optionally restricted to the rows a reference can match, with a provenance sidecar. A GWAS Catalog study is harmonised when the Catalog publishes it so, else its one submitted file (marked `harmonised: false`). A bare accession also works as sumstats input (`allelign align GCST006630 ...`, `read_sumstats("GCST006630")`). It is cached for offline reuse in `$ALLELIGN_CACHE_DIR`, then `$XDG_CACHE_HOME/allelign`, then `~/.cache/allelign`, using the first configured location.
- **Alignment.** ldpred3's harmoniser:
  - identifier matching with coordinate checks, so a build mix-up is unmatched rather than silently accepted;
  - strand flips;
  - ambiguous pairs dropped;
  - multi-allelic sites;
  - coverage diagnosis that names a build mismatch;
  - automatic genome-build detection and UCSC chain liftover between GRCh37 and GRCh38 when an alignment shows a mismatch;
  - identifier re-anchoring;
  - a declared-build check.
- **QC.**
  - File-level filters.
  - SD consistency against reference frequencies.
  - Allele-frequency concordance, with a safety valve for ancestry mismatch.
  - Imputed per-variant N, the genomic-control undo, implied N, λGC and long-range LD regions.
  - The split-half LD-consistency screen (DENTIST-style) with full-window confirmation, on dense, int8, low-rank or lazily provided LD, or on LD formed block by block from a PLINK `.bed` reference.
- **Effect sizes.** ldpred3 weight tables, PGS Catalog reading and writing, and alignment of either to a reference.

[docs/guide.md](docs/guide.md) explains the workflow, allele conventions and diagnostic limits, with one overview figure, API rules and defaults. A hands-on pass over download → inspect → clean → align is [docs/walkthrough.md](docs/walkthrough.md), with the same flow as a notebook in [docs/walkthrough.ipynb](docs/walkthrough.ipynb).

## Consumers

- **ldpred3** reads, aligns, QCs and writes weights through allelign. Its modules re-export allelign under their old names, so sibling imports keep working. It keeps the pipeline-specific parts: whole-block DENTIST with low-rank Woodbury updates, the BLAS gate for a pooled screen, its float32 eigensolver (passed to the screen), and the qc_log report blocks. allelign's parity tests are the contract.
- **ppb** takes chromosome labels, reverse complements and strand ambiguity from `allelign.alleles` and keeps its own position-only join.
- **bipred** takes the region table, long-range mask, strict implied-N diagnostic and weight-file I/O from allelign. Its wrapper includes APOE by default; its LDpred2-style SD diagnostic stays in bipred. Trait preparation still goes through ldpred3.
- **gwfm, multipgs and SMARTpred** use allelign for reading, alignment, QC and weight-file I/O. multipgs aligns both scoring files and fitted weights with `harmonize_weights`. SMARTpred and the LDpred3 harvester share the header-only `resolve_gwas_catalog_columns` rules while retaining streamed filtering. LD caches, prepared traits, the fit and pipeline reports stay in ldpred3.

## References

- Chen W, Wu Y, Zheng Z, et al. [Improved analyses of GWAS summary statistics by reducing data heterogeneity and errors](https://doi.org/10.1038/s41467-021-27438-7). *Nature Communications* (2021). The LD-consistency screen is DENTIST's statistic.
- Privé F, Arbel J, Aschard H, et al. [Identifying and correcting for misspecifications in GWAS summary statistics and polygenic scores](https://doi.org/10.1016/j.xhgg.2022.100136). *HGG Advances* (2022). Source of the SD and frequency checks; the per-variant N imputation adapts its information proxy.
- Lambert SA, Gil L, Jupp S, et al. [The Polygenic Score Catalog as an open database for reproducibility and systematic evaluation](https://doi.org/10.1038/s41588-021-00783-5). *Nature Genetics* (2021).
- Sollis E, Mosaku A, Abid A, et al. [The NHGRI-EBI GWAS Catalog: knowledgebase and deposition resource](https://doi.org/10.1093/nar/gkac1010). *Nucleic Acids Research* (2023).
- Yengo L, Vedantam S, Marouli E, et al. [A saturated map of common genetic variants associated with human height](https://doi.org/10.1038/s41586-022-05275-y). *Nature* (2022). A large GWAS illustrating why LD-reference quality matters.

## AI assistance

Parts of the code and documentation were generated with AI assistance and reviewed by the maintainer. The licence terms are unchanged.

## Status

Version 0.3.7. MIT licence. If you use allelign, please cite it — see
[CITATION.cff](CITATION.cff).
