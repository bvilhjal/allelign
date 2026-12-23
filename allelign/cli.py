"""Command-line interface: ``allelign inspect | clean | align | pgs-export | download``.

``align --ld-screen`` adds the LD-consistency screen, with LD computed from the
reference fileset's own genotypes (``.bed``/``.fam`` beside the ``.bim``).
``download`` fetches a published summary-statistics or scoring file by its
source reference (GWAS Catalog accession, ``FINNGEN:R11:I9_AF`` and the
other providers in :mod:`allelign.download`).
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import __version__
from . import status as _st
from ._common import atomic_text, finite_control


def _columns(pairs):
    out = {}
    for item in pairs or []:
        if "=" not in item:
            raise SystemExit(f"allelign: --column expects FIELD=COLUMN, got {item!r}")
        field, col = item.split("=", 1)
        out[field.strip()] = col.strip()
    return out


def _read_kwargs(args):
    kwargs = _columns(args.column)
    if args.n_eff is not None:
        kwargs["n_eff"] = args.n_eff
    if args.n_cases is not None or args.n_controls is not None:
        kwargs["n_cases"] = args.n_cases
        kwargs["n_controls"] = args.n_controls
    return kwargs


def _read(args):
    from .sumstats import read_sumstats
    return read_sumstats(args.sumstats, **_read_kwargs(args))


def _qc(args, ss, status):
    from .qc import qc_sumstats
    if args.no_qc:
        return np.ones(len(ss), dtype=bool), {"skipped": True}
    return qc_sumstats(ss, min_n_ratio=args.min_n_ratio, min_maf=args.min_maf,
                       min_info=args.min_info, max_chisq=args.max_chisq,
                       drop_duplicates=not args.keep_duplicates, status=status)


def _write_log(out, log):
    with atomic_text(f"{out}.log.json") as fh:
        json.dump(log, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")


def _write_status(path, ss, status):
    _st.write_status_table(path, id=ss.id, chrom=ss.chrom, pos=ss.pos,
                           ea=ss.ea, oa=ss.oa, codes=status)


def cmd_inspect(args):
    from .sumstats import inspect_columns
    info = inspect_columns(args.sumstats, **_read_kwargs(args))
    print(json.dumps(info, indent=2))
    return 1 if info["missing"] else 0


def cmd_clean(args):
    ss = _read(args)
    status = _st.new_status(len(ss))
    keep, qc_log = _qc(args, ss, status)
    out = ss.subset(keep)
    out.write(args.out)
    if args.status_out:
        _write_status(args.status_out, ss, status)
    _write_log(args.out, {"allelign": __version__, "parse": ss.parse_log,
                          "qc": qc_log, "status": _st.status_counts(status)})
    print(f"allelign: kept {len(out):,} of {len(ss):,} rows -> {args.out}",
          file=sys.stderr)
    return 0


def cmd_align(args):
    from .build import BuildMismatchError, check_build, normalize_build
    from .align import (coverage_message, harmonize, reanchor_on_identifier,
                            reference_coverage)
    from .lift import liftover
    from .qc import gwas_af_on_counted_allele
    from .sumstats import Sumstats
    from .variants import read_variants

    min_coverage = finite_control("minimum reference coverage",
                                  args.min_reference_coverage, lower=0, upper=1)
    lift_declared = None
    try:
        build = check_build(args.sumstats_build, args.reference_build)
    except BuildMismatchError:
        if not args.reanchor_on_identifier and args.no_liftover:
            raise
        build = {"declared": normalize_build(args.sumstats_build),
                 "reference": normalize_build(args.reference_build),
                 "status": "reanchored" if args.reanchor_on_identifier else "lifted"}
        if not args.reanchor_on_identifier:
            lift_declared = (build["declared"], build["reference"])
    build["output"] = (build["reference"] if args.reanchor_on_identifier or lift_declared
                       else build["reference"] or build["declared"])
    ref = read_variants(args.reference).freeze()
    ss = _read(args)
    status = _st.new_status(len(ss))
    keep, qc_log = _qc(args, ss, status)
    n_input = len(ss)
    rows = (np.flatnonzero(keep) if args.status_out or args.ld_screen
            or args.reanchor_on_identifier else None)
    sub = ss if keep.all() else ss.subset(keep)
    del keep
    log = {"allelign": __version__, "parse": ss.parse_log, "qc": qc_log,
           "build": build}
    if not args.status_out:
        del ss
    if lift_declared:
        sub, log["liftover"] = liftover(sub, *lift_declared)
    if args.reanchor_on_identifier:
        sub, log["reanchor"], rkeep = reanchor_on_identifier(
            sub, ref, return_keep=True)
        status[rows[~rkeep]] = _st.REANCHOR_DROPPED
        rows = rows[rkeep]
    sub_status = _st.new_status(len(sub)) if args.status_out else None
    automatic = not (args.no_liftover or lift_declared or args.reanchor_on_identifier)
    h = harmonize(sub, ref, drop_ambiguous=not args.keep_ambiguous,
                  status=sub_status, liftover="auto" if automatic else False)
    if sub_status is not None:
        # Per-row harmonisation reasons (the row loop) only when a status
        # table was asked for; otherwise the harmonize log has the counts.
        status[rows] = np.where(status[rows] == 0, sub_status, status[rows])
    log["harmonize"] = h.log
    automatic_lift = h.log.get("liftover") or {}
    if automatic_lift.get("applied"):
        # The aligned rows carry the reference's coordinates, whatever the
        # declared sumstats build said.
        build.update(output=automatic_lift["target"], status="lifted",
                     lifted_from=automatic_lift["source"])
    coverage = reference_coverage(sub, ref, h)
    log["coverage"] = coverage
    message = coverage_message(coverage, label=str(args.sumstats))
    if message:
        print(f"allelign: {message}", file=sys.stderr)
    passed = np.ones(len(h), dtype=bool)
    if args.ld_screen:
        passed, log["ld_screen"] = _ld_screen(args, ref, h)
        status[rows[h.src_index[~passed]]] = _st.LD_INCONSISTENT
    vi, src = h.var_index[passed], h.src_index[passed]
    aligned = Sumstats(
        id=np.asarray(ref.id, dtype=object)[vi],
        chrom=np.asarray(ref.chrom, dtype=object)[vi],
        pos=np.asarray(ref.pos, dtype=np.int64)[vi],
        ea=np.asarray(ref.a1, dtype=object)[vi],
        oa=np.asarray(ref.a2, dtype=object)[vi],
        beta=h.beta[passed], se=h.se[passed], n_eff=h.n_eff[passed],
        eaf=gwas_af_on_counted_allele(sub.eaf, src, h.flipped[passed]),
        info=np.asarray(sub.info, dtype=float)[src])
    aligned.write(args.out)
    if args.status_out:
        _write_status(args.status_out, ss, status)
        log["status"] = _st.status_counts(status)
    else:
        log["status_before_harmonize"] = _st.status_counts(status)
    _write_log(args.out, log)
    print(f"allelign: aligned {len(aligned):,} of {n_input:,} rows to "
          f"{len(ref):,} reference variants -> {args.out}", file=sys.stderr)
    if not len(aligned):
        print("allelign: no variants survived alignment and screening", file=sys.stderr)
        return 1
    fraction = len(aligned) / len(ref)
    if fraction < min_coverage:
        print(f"allelign: final reference coverage {fraction:.2%} is below "
              f"the required {min_coverage:.2%}", file=sys.stderr)
        return 1
    return 0


def _ld_screen(args, ref, h):
    """Keep-mask over the aligned rows, and its log, from the reference genotypes."""
    from .genotypes import (Bed, ld_consistency_screen_genotypes,
                            read_sample_list)
    if not str(args.reference).endswith(".bim"):
        raise ValueError("--ld-screen needs a PLINK 1 --reference (.bim with "
                         ".bed and .fam beside it)")
    samples = read_sample_list(args.ld_keep) if args.ld_keep else None
    bed = Bed(args.reference, variants=ref, samples=samples)
    options = {"rounds": args.ld_rounds, "threshold": args.ld_threshold,
               "ncores": args.ncores}
    keep, stats = ld_consistency_screen_genotypes(
        bed, h.var_index, h.beta / h.se, n_eff=h.n_eff, max_block=args.ld_block_size,
        seed=args.seed, return_stats=True, **options)
    stats.update(options, n_reference_samples=bed.n_samples,
                 max_block=args.ld_block_size, seed=args.seed)
    print(f"allelign: LD screen dropped {stats['n_dropped']:,} of "
          f"{stats['n_tested']:,} tested variants ({bed.n_samples:,} "
          "reference samples)", file=sys.stderr)
    return keep, stats


def cmd_pgs_export(args):
    from .weights import read_weights, write_pgs_scoring_file
    wt = read_weights(args.weights, sd_source=args.sd_source)
    write_pgs_scoring_file(args.out, wt, genome_build=args.genome_build,
                           pgs_id=args.pgs_id, trait_reported=args.trait)
    print(f"allelign: wrote {len(wt):,} variants -> {args.out}", file=sys.stderr)
    return 0


def cmd_download(args):
    from .download import download_ref, fetch_ref, read_keep_ids, resolve_ref
    if args.dry_run:
        plan = resolve_ref(args.ref, build=args.build)
        print(json.dumps(plan, indent=2, sort_keys=True, default=str))
        return 0
    if args.out is None:
        if args.keep_ids:
            raise ValueError("--keep-ids needs -o: a filtered file must "
                             "not enter the download cache")
        if args.no_meta:
            raise ValueError("--no-meta needs -o: cached files keep their "
                             "provenance sidecar")
        dest = fetch_ref(args.ref, build=args.build)
        note = ""
        try:
            with open(f"{dest}.meta.json") as fh:
                if json.load(fh).get("harmonised") is False:
                    note = "; submitted file, not harmonised"
        except (OSError, ValueError):
            pass
        print(dest)
        print(f"allelign: {args.ref} -> {dest} (download cache{note})",
              file=sys.stderr)
        return 0
    keep_ids = read_keep_ids(args.keep_ids) if args.keep_ids else None
    record = download_ref(args.ref, args.out, build=args.build,
                          keep_ids=keep_ids, meta=not args.no_meta)
    kept = f", kept {record['n_kept']:,} of {record['n_input']:,} rows" \
        if "n_kept" in record else ""
    note = "; submitted file, not harmonised" \
        if record.get("harmonised") is False else ""
    print(f"allelign: downloaded {record['label']} -> {args.out} "
          f"({record['n_bytes_written']:,} bytes{kept}{note})",
          file=sys.stderr)
    return 0


def _add_read_options(p):
    p.add_argument("sumstats", help="summary-statistics file (.gz accepted) "
                                    "or source reference (GCST006630, "
                                    "FINNGEN:R11:I9_AF, ...), downloaded "
                                    "once into the cache")
    p.add_argument("--column", action="append", metavar="FIELD=COLUMN",
                   help="force a field to a column (name or 0-based index)")
    p.add_argument("--n-eff", type=float, default=None,
                   help="constant effective N for every row")
    p.add_argument("--n-cases", type=float, default=None)
    p.add_argument("--n-controls", type=float, default=None)


def _add_qc_options(p):
    p.add_argument("--no-qc", action="store_true", help="skip file-level QC")
    p.add_argument("--min-n-ratio", type=float, default=0.7)
    p.add_argument("--min-maf", type=float, default=0.01)
    p.add_argument("--min-info", type=float, default=0.7)
    p.add_argument("--max-chisq", type=float, default=None)
    p.add_argument("--keep-duplicates", action="store_true")
    p.add_argument("--status-out", default=None,
                   help="per-input-row status table (TSV, .gz accepted)")


def _ld_default(name):
    from . import ldcheck
    return getattr(ldcheck, name)


def build_parser():
    ap = argparse.ArgumentParser(
        prog="allelign",
        description="Read, align and QC GWAS summary statistics and PGS weights.")
    ap.add_argument("--version", action="version", version=f"allelign {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="show the detected column mapping")
    _add_read_options(p)
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("clean", help="parse, QC and write the canonical table")
    _add_read_options(p)
    _add_qc_options(p)
    p.add_argument("-o", "--out", required=True)
    p.set_defaults(func=cmd_clean)

    p = sub.add_parser("align", help="parse, QC and align to a .bim/.pvar")
    _add_read_options(p)
    _add_qc_options(p)
    p.add_argument("--reference", required=True, help=".bim or .pvar file")
    p.add_argument("--min-reference-coverage", type=float, default=0.0,
                   metavar="FRACTION",
                   help="exit 1 below this fraction of the reference after screening")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--keep-ambiguous", action="store_true",
                   help="keep A/T and C/G pairs assuming the reference strand")
    p.add_argument("--reanchor-on-identifier", action="store_true",
                   help="take coordinates from the reference's rsIDs")
    p.add_argument("--no-liftover", action="store_true",
                   help="never lift the statistics to the reference's build "
                        "(by default a detected or declared mismatch is lifted over)")
    p.add_argument("--sumstats-build", default=None)
    p.add_argument("--reference-build", default=None)
    g = p.add_argument_group(
        "LD-consistency screen",
        "drop variants whose z-score disagrees with its neighbours' given the "
        "reference LD. A reference of a few hundred samples flags more "
        "variants than one of thousands; see docs/guide.md.")
    g.add_argument("--ld-screen", action="store_true",
                   help="screen with LD from the --reference .bed")
    g.add_argument("--ld-keep", default=None, metavar="FILE",
                   help="reference samples to use for LD (FID IID or IID per "
                        "line), e.g. the one ancestry matching the GWAS")
    g.add_argument("--ncores", type=int, default=1, help="parallel LD blocks (default 1)")
    g.add_argument("--ld-block-size", type=int, default=2000,
                   help="maximum variants per LD block (default 2000)")
    g.add_argument("--ld-rounds", type=int, default=_ld_default("DEFAULT_ROUNDS"),
                   help="screen passes (default 4); from 4, blocks still dropping "
                        "variants continue for up to 64 (or this many, if more)")
    g.add_argument("--ld-threshold", type=float,
                   default=_ld_default("DEFAULT_THRESHOLD"),
                   help="chi-square cut for an outlier")
    g.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_align)

    p = sub.add_parser("pgs-export",
                       help="ldpred3 weights -> PGS Catalog scoring file")
    p.add_argument("weights", help="standardised weights with AF_REF and SD_REF")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--genome-build", required=True, choices=("GRCh37", "GRCh38"))
    p.add_argument("--pgs-id", default=None)
    p.add_argument("--trait", default=None)
    p.add_argument("--sd-source", choices=("empirical", "hwe"), default=None)
    p.set_defaults(func=cmd_pgs_export)

    p = sub.add_parser(
        "download", help="fetch published sumstats or a PGS score by reference",
        description="Resolve a source reference (GWAS Catalog GCST accession, "
                    "FINNGEN:R11:I9_AF, COVIDHGI:R7:C2, GBMI:ASTHMA:EUR, "
                    "EQTL:QTS000001:QTD000001:ENSG00000008128 or a PGS id) "
                    "and download it with a <out>.meta.json provenance "
                    "sidecar.")
    p.add_argument("ref")
    p.add_argument("-o", "--out", default=None,
                   help="output file (default: the download cache, "
                        "$ALLELIGN_CACHE_DIR, $XDG_CACHE_HOME/allelign or ~/.cache/allelign; the "
                        "cached path is printed)")
    p.add_argument("--build", choices=("GRCh37", "GRCh38"), default=None,
                   help="preferred harmonised build for a PGS score "
                        "(default GRCh37, then GRCh38, then the submitted "
                        "file)")
    p.add_argument("--keep-ids", default=None, metavar="FILE",
                   help="rsID list, .bim or .pvar: stream only matching rows "
                        "(comma-joined rsids match on any part)")
    p.add_argument("--no-meta", action="store_true",
                   help="do not write the <out>.meta.json sidecar")
    p.add_argument("--dry-run", action="store_true",
                   help="resolve and print the plan without downloading")
    p.set_defaults(func=cmd_download)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError, EOFError) as error:
        print(f"allelign: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
