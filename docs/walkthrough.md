# allelign walkthrough

The workflow of an analysis start to finish: fetch a published file, see
what is in it, clean it, align it against a reference. The same flow in
Python is [walkthrough.ipynb](walkthrough.ipynb); the rules and defaults
behind every step are in [guide.md](guide.md).

Run the examples with the [checkout installation](../README.md#install)
for the unreleased options described in the guide.

Studies run to hundreds of megabytes and more, so resolve before
downloading, and restrict a download to your reference's variants when the
whole file is more than you need.

## 1. Fetch

```bash
allelign download GCST91000728 -o gwas.h.tsv.gz --dry-run   # plan, no download
allelign download GCST91000728 -o gwas.h.tsv.gz --keep-ids reference.bim
```

Omit `--keep-ids` to fetch the full deposit. Other providers use the same
command with their own reference format:

```bash
allelign download FINNGEN:R11:I9_AF -o finngen.tsv.gz --keep-ids reference.bim
allelign download EQTL:QTS000001:QTD000001:ENSG00000008128 -o eqtl.tsv
```

The reference grammar covers the GWAS Catalog (`GCST…`), the PGS Catalog
(`PGS…`), FinnGen, COVID-HGI, GBMI and the eQTL Catalogue (guide.md §6).
`--keep-ids` takes a text file with one variant ID per line, a `.bim` or a
`.pvar`, and streams only
matching rows; a comma-joined FinnGen `rsids` cell matches on any part.
The eQTL reference names one molecular trait, and only that trait's rows
are written, because the bulk file holds every trait the dataset tested.

Each download leaves `<out>.meta.json` beside the file: URL, provider,
trait, SHA-256 and filter counts. Keep it with the data.

You can also skip naming a file at all: `allelign download GCST006630`
fetches into the [cache](guide.md#6-downloading-public-summary-statistics)
and prints its path, and the
later steps accept the bare reference in place of a file —
`allelign inspect GCST006630`, `allelign align GCST006630 --reference ...`
— downloading once and reusing the cached file. Where the Catalog has no
harmonised file (as for `GCST006630`), the submitted file is used and
flagged as such; its build and alleles are the submitter's.

## 2. Inspect

```bash
allelign inspect gwas.h.tsv.gz
```

This prints the detected column mapping, flags effect columns with no usable
values in the sample, and exits non-zero when a required column is missing.
Providers that omit sample size need you to supply it. For a FinnGen
case-control deposit, substitute the published case and control counts for
the example values below:

```bash
allelign clean finngen.tsv.gz --n-cases 41000 --n-controls 320000 -o finngen.clean.tsv.gz
```

## 3. Clean

```bash
allelign clean gwas.h.tsv.gz -o clean.tsv.gz --status-out clean.status.tsv
```

File-level QC drops invalid rows, duplicates, low-N, rare and
poorly-imputed variants (thresholds in guide.md §3). `--status-out` writes
one row per variant read from `gwas.h.tsv.gz` recording the QC decision, and
`clean.tsv.gz.log.json` holds the parse and QC records.

## 4. Align

This example uses a GRCh38 deposit and a GRCh37 reference. Check both builds
before aligning, and substitute the builds for your files. Use `--no-qc`
on the output of `clean` to avoid applying the median-N floor a second time.
`aligned.status.tsv` describes the rows read from `clean.tsv.gz`.

```bash
allelign align clean.tsv.gz --reference reference.bim -o aligned.tsv.gz \
    --no-qc --sumstats-build GRCh38 --reference-build GRCh37 \
    --min-reference-coverage 0.1 --status-out aligned.status.tsv
```

You can also align the original file directly. This runs file QC once and
records QC and alignment decisions in a single status table.

```bash
allelign align gwas.h.tsv.gz --reference reference.bim -o aligned.direct.tsv.gz \
    --sumstats-build GRCh38 --reference-build GRCh37 \
    --min-reference-coverage 0.1 --status-out aligned.direct.status.tsv
```

Effects come out on the reference's counted alleles. The example requires at
least 10% of the reference in the final output. Choose a fraction appropriate
for your inputs. Below it, `align` exits with status 1. Check the exit status
before using the output, and inspect the coverage log if it fails.

With a matching `.bed` and `.fam`, `--ld-screen --ld-keep eur_samples.txt`
adds the LD-consistency screen and marks its drops `dentist_outlier`. Give one
IID or one `FID IID` pair per line in the sample file. `--ncores` defaults to 1.
The screen can flag valid associations near strong signals, especially with a
small reference panel. See the [limits in the guide](guide.md#ld-consistency-screen).

## 5. Scores

```bash
allelign download PGS000337 -o score.txt.gz
allelign pgs-export prs.weights.tsv -o PGS_my.txt --genome-build GRCh37
```

A PGS Catalog score downloads like a study and is aligned to a reference
with `harmonize_weights`; the notebook shows this on PGS000001.
`pgs-export` converts fitted ldpred3 weights with `AF_REF` and `SD_REF` from
the fit. Use `--sd-source hwe` or `--sd-source empirical` to label an existing
SD scale when necessary.
