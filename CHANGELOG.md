# Changelog

All notable changes are recorded here, in [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) style.

## [Unreleased]

## [0.3.8] - 2026-12-28

### Changed

- The LD screen reads only a window's rows of a low-rank LD factor.

### Fixed

- The SD check no longer drops strong associations in GWAS with few cases.
  There the standard error reflects the genotype SD of the cases, so the
  strongest risk and protective alleles looked inconsistent with the
  reference. The limits now widen towards the SD at the frequency the effect
  implies in cases, under both rules. Weak effects barely move them. Filtered
  variant sets can change.

## [0.3.7] - 2026-12-24

### Fixed

- A frequency difference exactly at the cutoff now passes even when
  subtraction rounds it just above the limit. This can also prevent the
  safety check from suspending genuine exclusions.
- Catalog headers now prefer an explicit effective sample size over a total,
  as the upload reader does. This can change fitted results. The new
  `allelign.catalog.catalog_n_source` reports the column kind and multiplier.

### Changed

- Duplicate checks are faster on files with mostly unique IDs and keep the
  same rows.

## [0.3.6] - 2026-12-23

### Changed

- The LD-consistency screen removes at most one variant per window in each
  pass. From the default four passes, a block still losing variants continues
  until a pass removes none, for up to 64 passes, and warns if it stops there.
  When several variants fail, one whose sign the rest of its window opposes
  goes first. In simulations this kept strong true signals next to a flipped
  allele and still caught clusters of flips. Screened variant sets can change.
- Checking a complete `n_eff` column is about 8 times faster at 1.4 million
  rows, with identical output.

### Fixed

- Liftover works again without a cached chain file. UCSC replaced its
  hg19-to-hg38 chain on 15 December 2026, and versions up to 0.3.5 reject the
  new file. Both files lift every position the same way, so cached copies of
  the old one remain valid.

## [0.3.5] - 2026-12-22

### Added

- `n_eff=` in `ld_consistency_screen`, `ld_consistency_screen_selected` and
  `ld_consistency_screen_genotypes`: per-variant sample sizes for the LD
  screen. Pass them with the original z-scores.

### Fixed

- `align --ld-screen` allows for sample sizes that vary between variants. For
  the same effect, a variant measured in more people has a larger z-score,
  which the screen read as an LD error. Each window now compares z-scores at
  its median N. A window with one sample size is screened as before.

## [0.3.4] - 2026-12-20

### Fixed

- GWAS Catalog overrides that mix submitted effects with harmonised
  alleles now raise. The reader and inspector agree on quoted fields.
  Duplicate selected headers require an explicit column index. Positions
  must be exact integers. PLINK tested alleles retain their ALT fallback.
- Automatic build detection requires 20 distinct matching loci. An
  automatic lift must give at least 20 allele matches and at least double
  the original count. Specify known builds for small inputs.
- Duplicate QC recognises swapped allele pairs without identifiers.
  A chi-square that overflows fails a finite cap. N imputation requires
  a finite positive total, and extreme maximum-N anchors trigger a warning.
- Gzip downloads are checked through the trailer before publication.
  PGS scores fall back to the submitted rsID when the harmonised ID is
  missing and export weights at round-trip precision.
- LD screening reports untestable BED variants and flags blocks with
  strong signals at risk of false removals. The drop rule is unchanged.
  BED screening accepts multiple workers. LD construction, packed-ID
  parsing and reference indexing use less temporary storage.

Memory and speed at 12 million rows, from the 2026-12-16 ldpred3 speed study
(`outputs/reviews/ldpred3/2026-12-16-speed-12m/`). Outputs are unchanged.

### Changed

- **`write_weights` writes in chunks.** One write per 65,536 rows instead of
  one per row, without a Python list of every column: about three quarters of
  the time on 12M rows and a quarter of the peak allocation. The file is the
  same byte for byte.
- **`read_sumstats` frees parsed blocks while it concatenates them**, which
  cuts the peak of a 12M-row read from about 2.5 GB to 1.7 GB.
- **The reference ID index is compact.** `variant_indices(...)[1]` is a
  read-only mapping that stores a unique identifier's row as an integer. It
  still returns row lists and compares equal to the former dict, builds in
  under half the time, and holds about 110 MB less per 2M variants.

Fixes from the 2026-12-14 SMARTpred round-2 review, which reads its inputs
through allelign (`outputs/reviews/SMARTpred/2026-12-14-round2/`, unit U08).

### Fixed

- **Quoted CSV and TSV read.** R's `write.csv` and `write.table` quote the
  header and character columns. The header read as `"SNP"`, so no allele
  column was found, and quoted rows read `beta` as NaN, so QC dropped them all.
  A delimited line with double quotes is now parsed as CSV on both the Python
  and the compiled path; unquoted files take the same path as before.
- **Space-padded allele cells.** `" a"` read as `" A"` and every such row
  failed alignment as an allele mismatch. Allele cells are now stripped.
- **Infinite EAF and INFO.** `inf` passed both floors, since the checks
  only looked at finite values. An infinite value now fails its floor; NaN
  still skips the check.
- **Chromosome `1.0`.** A CHR column that went through a float round trip
  (`1.0`, `chr1.0`) matched nothing by position. `normalize_chrom` reads an
  integral float label as the integer.
- **Fractional and huge positions.** `10001.9` was truncated to locus 10001,
  and a position beyond int64 raised a bare `OverflowError`. Both now read as
  missing (0), like `NA`, on both parser paths.

Fixes from the 2026-12-11 methods and code review
(`outputs/reviews/allelign/2026-12-11-methods-code/`).

### Changed

- **COVID-HGI effective N is four times larger.** R7's
  `all_inv_var_meta_effective` stores `floor(sum_i a_i b_i / (a_i + b_i))`
  over cohorts, a quarter of the balanced `4/(1/N_case + 1/N_control)` scale.
  `read_sumstats` now multiplies it by four and records
  `parse_log["n_eff_scale"]`; `inspect_columns` reports `n_scale`.
  Results fitted on these files before this change used a quarter of N.
- `impute_n_eff` bins by minor-allele frequency, keeps tied frequencies in
  one bin and falls back to the raw quantile when fewer than two bins remain,
  so neither the counted allele nor row order changes the estimate. INFO now
  multiplies the capped estimate; a known zero gives N = 0 instead of the full
  N, and missing or negative INFO leaves N unchanged (`n_info_unusable`).
- Without both `hm_effect_allele` and `hm_other_allele`, every `hm_` column
  is ignored rather than mixed with submitted columns, which could attach an
  effect to the wrong allele. Explicit mappings still win.
- `parse_log["source"]["sha256"]` is now `sha256_at_fetch`: the cached file is
  not re-hashed.
- **`Bed.read` decodes only the selected samples.** With `samples=`, each
  selected sample's two-bit code is read from its byte, 256 samples at a
  time, instead of decoding every sample first; a whole-panel read looks up
  four calls per byte at once, and the packed rows are read in place. The
  result is byte-identical; reading 500 of 50,000 samples at 1,024 variants
  traced a 13.3 MiB peak instead of 73.7 MiB
  (`outputs/reviews/family/2026-12-12-kernel-fixes/`).

### Fixed

- `ld_blocks_from_genotypes(..., dtype=np.int8)` stores `round(127 R)`; a plain
  cast truncated every correlation to 0 and silently disabled the LD screen.
  Dense int8 LD with a diagonal other than 127, and other integer types, are
  refused.
- A two-column keep file (`--ld-keep`, `read_sample_list`) is matched as
  `FID IID` pairs, and a bare IID found in several families is refused.
  Before, the family ID was discarded.
- `NA`, `.`, `-` and similar identifier tokens count as missing: duplicate QC
  keys such rows by coordinates and alleles instead of dropping them all, and
  they never match by identifier.
- PGS Catalog rows with a populated `dosage_{0,1,2}_weight` are counted as
  non-additive (`n_dosage_specific`) and dropped by default.
- `liftover` places a multibase variant by its whole interval: in a reversed
  block an equal-length substitution moves to its lower lifted end, and
  indels there, or intervals across a chain gap, are left unmapped
  (`n_multibase_unresolved`). A lifted `ScoringFile` reports the target build.
- `allelign align` names the reference build as `build.output` after an
  automatic liftover (with `lifted_from`), not the declared source build.
- An unusable p-value (0, 1, missing) falls back to a `LOG10P` column for SE.
- Packed `CHR:POS` identifiers are unpacked even when the first 100 ids are
  rsIDs.
- `harmonize(..., status=)` keeps a row's first rejection code, including
  across the automatic-liftover retry.
- A headerless five-column `.pvar` (no CM) is read; malformed widths report
  the line number.
- The BED LD screen gathers each block's z-scores without copying the whole
  vector per block.

## [0.3.3] - 2026-12-04

### Added

- A methods overview figure in the guide, with a reproducible PNG/PDF generator.

### Changed

- The guide now includes the workflow and overview figure, allele and
  sample-size examples, and explicit distinctions between default filters,
  optional diagnostics, row statuses and untested variants.

### Fixed

- The low-coverage alignment warning no longer says that LDSC keeps the full
  reference M, which depends on the consumer (ldpred3 0.10.7 and later scores
  the fitted variants with M set to their count). It now states that h2 and
  polygenicity estimated from the covered variants do not describe the whole
  reference.

## [0.3.2] - 2026-11-20

### Added

- `tests/test_consumer_surface.py` pins the private names ldpred3 imports from
  allelign, so renaming one fails here rather than in a fresh ldpred3 install.
- `allelign align --min-reference-coverage` can require a minimum fraction of
  the reference to survive alignment and screening.

### Fixed

- Detect build mismatches among unmatched rows with shared identifiers,
  including when the summary statistics are much denser than the reference.
  Liftover keeps variable-length allele and identifier strings.
- Read log odds ratios wherever beta is missing, using the harmonised
  effect columns together. Recognise fastGWA `AF1` and COVID-HGI `rsid`,
  and retain packed Neale coordinates on sex chromosomes.
- Filter downloads on the same identifier column the reader uses, cache PGS
  scores by build preference, and validate transfer lengths before publishing
  downloads. Cache filenames must be single path components.
- Align PGS rows with incomplete allele pairs when the reference determines
  a unique variant and effect sign. Export `allelefrequency_effect`.
- New atomic outputs respect the umask and replacements preserve file
  permissions. Empty CLI alignments exit 1 and retain diagnostics.
- Classify a shared identifier at one disagreeing locus as unmatched, even
  if the reference has several allele records there.

## [0.3.1] - 2026-11-05

### Fixed

- Diagnose unmatched rows on their lifted coordinates after automatic
  liftover. Partial reference coverage with allele-rejected rows no longer
  masquerades as an unresolved build mismatch; remaining coordinate
  mismatches and unmapped-row counts are preserved.

### Changed

- Consolidated the Hardy--Weinberg variance and SD-scaling expressions used
  by the QC diagnostics. Numerical results and ldpred3 parity are unchanged.

## [0.3.0] - 2026-10-29

### Added

- Automatic genome-build detection and liftover. `harmonize` (and so
  `harmonize_weights` and `allelign align`) checks an alignment covering
  under half of the reference for the build-mismatch signature on a row
  sample; `detect_build` then names both builds by testing which UCSC
  liftover makes the rows agree with the reference, and the rows are lifted
  and matched again (`liftover="auto"`, default; `liftover=False` or
  `--no-liftover` turns it off). The new `lift` module (`liftover`,
  `detect_build`, `load_chain`, `fetch_chain`) parses the UCSC chain files,
  downloaded once into the cache and checked by SHA-256, with NumPy.

### Changed

- `allelign align` lifts mismatched `--sumstats-build`/`--reference-build`
  declarations over instead of refusing them (`status="lifted"`); the old
  refusal needs `--no-liftover`.
- The test suite runs with a per-test cache and no network access
  (`tests/conftest.py`).

## [0.2.0] - 2026-10-29

### Added

- A bare source reference anywhere a sumstats file goes: `read_sumstats`,
  `inspect_columns`, `detect_columns` and `inspect`/`clean`/`align` accept
  e.g. `GCST006630` when no such local file exists, downloading once via the
  new `fetch_ref` into `cache_dir()` (`$ALLELIGN_CACHE_DIR`, else
  `~/.cache/allelign`) and reusing it offline; provenance lands in
  `parse_log["source"]`. `allelign download REF` without `-o` fills the
  cache and prints the path (`--keep-ids`/`--no-meta` still need `-o`).
- GWAS Catalog studies with no harmonised file fall back to their one
  submitted file (found in the study's FTP directory), marked
  `harmonised: false` in the plan, sidecar and a warning; zero or several
  submitted files are an error naming them, never a guess. Previously such
  studies (e.g. `GCST006630`) could not be downloaded at all.
- `read_sumstats` unpacks `CHR:POS[:...]` identifiers (METAL `MarkerName`)
  into chrom/pos when the file has no coordinate columns
  (`parse_log["coords_from_id"]` counts them), so such submitted files can
  match a reference positionally. Files with coordinate columns are
  unchanged.
- `allelign download` (`parse_ref`, `resolve_ref`, `download_ref`,
  `read_keep_ids`): fetch published sumstats and PGS scores by reference
  (GWAS Catalog, PGS Catalog, FinnGen, COVID-HGI, GBMI, eQTL Catalogue;
  the eQTL trait is row-filtered at download), streamed and atomic with a
  `<out>.meta.json` provenance sidecar. `--keep-ids` restricts a download
  to a reference's variants; `--dry-run` prints the resolved plan.
  `all_meta_af` joins the frequency aliases. The suite runs offline through
  an injectable opener; endpoints verified against the live services.
- An AI-assistance note in the README and the guide.
- A CLI walkthrough (docs/walkthrough.md) and an executable notebook
  (docs/walkthrough.ipynb).
- References: README and docs/guide.md cite the methods implemented — DENTIST
  (the LD-consistency screen), the SD/AF checks and per-variant N imputation,
  the PGS Catalog scoring format, the GWAS Catalog `hm_` layout, and the
  height-GWAS screen example.

### Changed

- Package authorship metadata (`pyproject.toml`, `CITATION.cff`) records the
  bvilhjal account; the LICENSE keeps the copyright name.
- Documentation trimmed: a shorter README command list, a plain reference
  list, a leaner walkthrough.
## [0.1.0] - 2026-10-29

### Added

- First public release, consolidating 0.1.0.dev1 through 0.1.0.dev8
  (recorded below).
- Public-release packaging: a PyPI publish workflow on GitHub releases
  (PyPI trusted publishing), README install-from-GitHub instructions and CI
  badge, trove classifiers and project URLs in `pyproject.toml`, and a
  `MANIFEST.in` so sdists carry the changelog, citation file and guide.

## [0.1.0.dev8] - 2026-10-28

### Fixed

- Parse only additive `TEST` rows (`ADD`, `ADD-CONDTL`), with matching Python
  and compiled paths, a warning and parse counts for discarded tests.
- Keep streamed Catalog alleles, effects and OR/z-score fallbacks in one
  orientation, including provider overrides; reject incomplete sets.
- Permit the documented CLI cross-build identifier reanchoring while retaining
  declared, reference and output builds in its log.
- Determine PGS coordinate build independently of the rsID column; mixed
  coordinates and undeclared harmonised builds remain unknown.
- Give exactly constant fractional dosage columns zero off-diagonal LD,
  including missing calls, without removing small real variation.
- `stats_out` on `ld_consistency_screen` records one trait. Several z
  columns raise and point at `return_stats`, instead of leaving the last
  column's counts in the caller's dict.
- `af_concordance_mask` checks `status` even when the safety valve drops
  nothing.
- `impute_n_eff` rejects an `anchor_quantile` outside [0, 1] and a
  non-integer `anchor_bins` with the usual control errors.
- `read_pvar` builds its column map once per header, not once per data row.
- An infinite position in an unmatched row is treated as missing by the
  coverage diagnosis, as the coordinate matcher already does.
- `read_scoring_file` counts unparsable positions
  (`n_unparsable_position`). They still become position 0.
- `write_weights` writes floats with `repr`, so `read_weights` gets the
  same bits back. Files written at 8 significant digits still parse.
- `write_pgs_scoring_file` no longer stamps `#variants_genome_wide` equal
  to the row count. `#variants_number` is that count; the genome-wide
  field would claim a chromosome subset or a hits list is the full score.
- `read_sumstats` documents that comma-separated files are not CSV-quoted.

## [0.1.0.dev7] - 2026-10-17

### Fixed

- Header-only inspection reports missing sample size and accepts the reader's
  scalar N and case/control arguments, including validation and precedence.
  `allelign inspect` accepts `--n-eff`, `--n-cases` and `--n-controls`.
- The header and reference row parser strip CRLF line endings when called
  directly, matching the normalised line endings of file reads.
- BED size errors report the full `.fam` sample count, even with a selection.
- CLI JSON logs are published atomically; failed writes preserve existing logs.
- The citation version matches the package version.

## [0.1.0.dev6] - 2026-10-16

### Added

- Header-only `resolve_gwas_catalog_columns` for streamed Catalog normalisers,
  including provider overrides, OR/z-score fallback columns and the rule
  against pairing submitted frequencies with harmonised alleles.
- Public `SCORING_COLUMNS` for PGS download validators. The old private name
  remains an alias for early consumers.
- Per-variant `reported_n` and an explicit `strict=True` policy in
  `implied_sample_size`, preserving bipred's input checks, arithmetic and
  median over all implied estimates. The default still uses positive finite
  estimates; both compare against the median reported N.
- Legacy benchmark aliases (`SNPname`, `logOR`, `hm_standard_error`,
  `samplesize`, `n_sample`, `total_sample_size`) in the shared GWAS vocabulary.

### Fixed

- Long-range LD masks preserve scalar and multidimensional input shapes while
  normalising chromosome labels. Region endpoints remain inclusive.
- `implied_sample_size` rejects nonboolean `binary` controls and mismatched
  `reported_n` vectors instead of relying on array truth values.

## [0.1.0.dev5] - 2026-10-13

### Fixed

- Explicit case/control column mappings take precedence over auto-detected N,
  including effective-N columns. Both counts must resolve; a scalar N or an
  explicit `n_eff` mapping still wins. Reading and header-only inspection agree.

## [0.1.0.dev4] - 2026-10-12

### Fixed

- `read_sumstats`, `detect_columns` and `inspect_columns` take N from an effective-N
  column (`Effective_N`, `N_effective`, `all_inv_var_meta_effective`) beside a total-N
  column such as `N`, as documented. They used to read the total, ~2.8x too high at 10% cases.

## [0.1.0.dev3] - 2026-10-12

### Changed

- Gzip weight and status tables use compression level 1 to reduce writing
  time. Decompressed text and atomic publication remain unchanged.

## [0.1.0.dev2] - 2026-10-10

### Added (0.1.0.dev2)

- `read_scoring_file(keep=...)` prefilters rows a reference cannot match, as multipgs's private `_reference_filter` did. `harmonize_weights` takes the weight mass over the whole file and counts the skipped rows as unmatched. `ScoringFile` gains `trait` and `__str__`, and `scoring_file_id` is public: multipgs now reads PGS Catalog files through allelign.
- Public `variant_indices`, the identifier index `harmonize` caches per table, for callers that look up identifiers against a reference.

### Fixed (0.1.0.dev2)

- A GWAS Catalog file read through its `hm_` columns without `hm_effect_allele_frequency` no longer pairs the submitted frequency with the harmonised alleles. The frequency is dropped and `parse_log["layout"]["eaf_dropped"]` says why.

### Added (0.1.0.dev1)

- First version, extracted from ldpred3 0.9.x with pieces of multipgs and bipred:
  - summary-statistics reader with the alias table, OR-to-beta, SE from p, and the optional Numba block parser;
  - harmoniser with both the vectorised join and the row loop, coverage and match diagnostics, and identifier re-anchoring;
  - file-level and reference QC (SD consistency, allele-frequency concordance with its safety valve, imputed N, genomic-control undo, implied N);
  - the split-half LD-consistency screen with full-window confirmation;
  - ldpred3 weight tables, PGS Catalog reading (from multipgs) and writing;
  - the per-variant status vocabulary;
  - the GRCh37 long-range LD regions (from bipred).
- Beyond ldpred3:
  - effective N from per-variant case and control counts;
  - PLINK2 `A1` resolved against `REF`/`ALT` (or `OMITTED`) row by row;
  - REGENIE `GENPOS` as position;
  - SE from `-log10 p` (`LOG10P`, `mlogp`);
  - GWAS Catalog `hm_` columns used as one consistent set;
  - PGC `FRQ_U_*` as the effect-allele frequency;
  - Neale `chr:pos:ref:alt` variant strings.
- `.bim`/`.pvar` readers, `harmonize_weights` (aligns frequencies and reports matched weight mass), `genomic_inflation`, LD blocks from reference genotypes, and a CLI (`inspect`, `clean`, `align`, `pgs-export`).
- `Bed`, a NumPy-only PLINK 1 `.bed` reader. It reads selected variants with coalesced seeks and can restrict to some samples (IIDs, indices or a mask).
- `ld_consistency_screen_genotypes` screens with LD formed block by block from a `.bed`, so a genome-wide reference never holds more than one block of LD. It is also available as `allelign align --ld-screen [--ld-keep FILE]`.
- Hooks ldpred3 uses to consume the screen: `ld_consistency_screen_selected` (screen a sparse selection without materialising it), `ncores` block pooling, `stats_out`, and a private eigensolver hook.
- CI (lint; py3.9 with numpy 1.20 and no Numba; py3.12 with Numba).

### Consumers

- ldpred3 0.9.9 imports allelign for reading, harmonisation, QC, weights and the split-half screen.
- ppb 0.0.1.dev10 takes its chromosome, reverse-complement and strand-ambiguity rules from `allelign.alleles`.
- bipred, gwfm, multipgs and SMARTpred (from 0.1.0.dev2) import reading, alignment, QC and weight-file I/O directly; multipgs's PGS Catalog reader is allelign's.

### Fixed (relative to the ldpred3 originals)

- The PGS Catalog export no longer claims `#sd_source=empirical` for a weights table that records no SD source; it writes `unspecified` and warns.
- The long-range LD mask normalises chromosome labels, so `chr6` matches.
