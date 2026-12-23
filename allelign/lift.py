"""Lift summary statistics between GRCh37 and GRCh38, and detect a build mismatch.

A GRCh38 file aligned to a GRCh37 reference matches about 1% of variants by
coordinate and still yields numbers. :func:`detect_build` names both builds
by asking which liftover makes the file's coordinates agree with the
reference's, and :func:`liftover` moves the coordinates with the UCSC chain
file. :func:`~allelign.align.harmonize` does both automatically when an
alignment shows the build-mismatch signature (``liftover="auto"``).

The UCSC chain files are downloaded once into the allelign cache
(:func:`~allelign.download.cache_dir`) and checked against their SHA-256.
A single-base variant lifts as a one-base region. A multibase allele must
lift across its whole interval, and alleles in reversed blocks are
reverse-complemented when their position can be resolved.
"""

from __future__ import annotations

import gzip
import hashlib
import shutil
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from http.client import IncompleteRead
from pathlib import Path

import numpy as np

from . import download as _dl
from .alleles import normalize_chrom, reverse_complement
from .weights import ScoringFile
from .build import _MIN_BUILD_MATCHES, normalize_build

__all__ = ["CHAIN_FILES", "Chain", "fetch_chain", "read_chain", "load_chain",
           "lift_positions", "liftover", "detect_build"]

#: UCSC chain files by ``(source, target)`` build, with their SHA-256.
CHAIN_FILES = {
    ("GRCh37", "GRCh38"): (
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz",
        "3830230bea2d5850e61b088edb25ec667eeb08df555a53ec3ac25c2a3542302d"),
    ("GRCh38", "GRCh37"): (
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/hg38ToHg19.over.chain.gz",
        "14a712e8e147d9fc8e9d87d51977b46f6f8ddb93efbe5d0843d86b6205f587b1"),
}

#: Files UCSC has since replaced that lift every position as the current one
#: does. A cached copy stays valid, so offline caches keep working.
_REPLACED_SHA256 = frozenset([
    # hg19ToHg38.over.chain.gz until 15 December 2026
    "5c0598e500ceb5a78c73086929e8ef993aec309bcafb595139b53d440b125a1d"])

#: Lifted positions are kept only on these chromosomes (not alt or random contigs).
PRIMARY_CHROMOSOMES = frozenset([str(c) for c in range(1, 23)] + ["X", "Y", "MT"])

#: :func:`detect_build` names another build only when its agreement with the
#: reference is at least this many times that of the next-best hypothesis.
DETECTION_MARGIN = 2.0


@dataclass(frozen=True)
class Chain:
    """Parsed chain: per source chromosome, sorted ungapped blocks.

    ``blocks[chrom]`` is ``(start, end, target_chrom, target_start, reverse,
    target_size)``, with 0-based half-open source intervals and the target
    start on the target's own strand.
    """

    source: str | None
    target: str | None
    blocks: dict


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_chain(source, target, *, cache=None, opener=None):
    """Path of the UCSC chain file from ``source`` to ``target``, downloading it once.

    The file lands in ``<cache>/liftover/`` (``cache`` overrides
    :func:`~allelign.download.cache_dir`) and must match its recorded SHA-256.
    """
    key = (normalize_build(source), normalize_build(target))
    if key not in CHAIN_FILES:
        raise ValueError(f"no chain file from {key[0]} to {key[1]}; "
                         f"available: {sorted(CHAIN_FILES)}")
    url, sha256 = CHAIN_FILES[key]
    directory = (Path(cache) if cache is not None else _dl.cache_dir()) / "liftover"
    path = directory / url.rsplit("/", 1)[-1]
    if path.is_file() and _sha256(path) in _REPLACED_SHA256 | {sha256}:
        return path
    directory.mkdir(parents=True, exist_ok=True)
    opener = opener if opener is not None else _dl._open
    try:
        with opener(url) as response, _dl._atomic_binary(path) as handle:
            shutil.copyfileobj(response, handle)
    except (OSError, IncompleteRead) as exc:
        raise ValueError(f"could not download the {key[0]} to {key[1]} chain "
                         f"file from {url} ({exc})") from exc
    if _sha256(path) != sha256:
        path.unlink()
        raise ValueError(f"{url}: the downloaded chain file does not match its "
                         "recorded SHA-256")
    return path


def read_chain(path, *, source=None, target=None):
    """Parse a UCSC chain file (plain or gzip) into a :class:`Chain`.

    Chromosome names are normalised (:func:`~allelign.alleles.normalize_chrom`).
    Source blocks that overlap are refused: a position must lift to one place.
    """
    path = Path(path)
    lists = defaultdict(lambda: ([], [], [], [], [], []))
    current = None
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        for line in handle:
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            if fields[0] == "chain":
                current = lists[normalize_chrom(fields[2])]
                t_pos = int(fields[5])
                q_name, q_size = normalize_chrom(fields[7]), int(fields[8])
                reverse, q_pos = fields[9] == "-", int(fields[10])
                continue
            if current is None:
                raise ValueError(f"{path}: block line before the first chain header")
            size = int(fields[0])
            for column, value in zip(current, (t_pos, t_pos + size, q_name, q_pos,
                                               reverse, q_size)):
                column.append(value)
            if len(fields) == 3:
                t_pos += size + int(fields[1])
                q_pos += size + int(fields[2])
    blocks = {}
    for chrom, (start, end, q_name, q_start, reverse, q_size) in lists.items():
        order = np.argsort(np.asarray(start, dtype=np.int64), kind="stable")
        start = np.asarray(start, dtype=np.int64)[order]
        end = np.asarray(end, dtype=np.int64)[order]
        if np.any(start[1:] < end[:-1]):
            raise ValueError(f"{path}: overlapping source blocks on chromosome "
                             f"{chrom}; such chain files are not supported")
        blocks[chrom] = (start, end, np.asarray(q_name, dtype=object)[order],
                         np.asarray(q_start, dtype=np.int64)[order],
                         np.asarray(reverse, dtype=bool)[order],
                         np.asarray(q_size, dtype=np.int64)[order])
    return Chain(normalize_build(source), normalize_build(target), blocks)


@lru_cache(maxsize=4)
def _cached_chain(path, source, target):
    return read_chain(path, source=source, target=target)


def load_chain(source, target, *, cache=None, opener=None):
    """The parsed UCSC chain from ``source`` to ``target`` (downloaded once, parsed once)."""
    source, target = normalize_build(source), normalize_build(target)
    path = fetch_chain(source, target, cache=cache, opener=opener)
    return _cached_chain(str(path), source, target)


def _normalized(chrom):
    """Normalised labels for a chromosome column, one call per distinct label."""
    values, inverse = np.unique(np.asarray(chrom).astype(str), return_inverse=True)
    labels = np.array([normalize_chrom(v) if v.strip() else "" for v in values],
                      dtype=object)
    return labels[inverse]


def lift_positions(chain, chrom, pos):
    """Lift 1-based positions; returns ``(chrom, pos, reverse, mapped)`` arrays.

    Unmapped positions, missing ones (``pos <= 0``) and positions landing
    off the primary chromosomes come back as ``''`` and ``0`` with
    ``mapped`` false.
    """
    norm = _normalized(chrom)
    pos = np.asarray(pos, dtype=np.int64)
    n = pos.size
    out_chrom = np.full(n, "", dtype=object)
    out_pos = np.zeros(n, dtype=np.int64)
    reverse = np.zeros(n, dtype=bool)
    for label in np.unique(norm):
        if label not in chain.blocks:
            continue
        rows = np.flatnonzero((norm == label) & (pos > 0))
        start, end, q_name, q_start, q_reverse, q_size = chain.blocks[label]
        p0 = pos[rows] - 1
        block = np.searchsorted(start, p0, side="right") - 1
        inside = block >= 0
        inside[inside] = p0[inside] < end[block[inside]]
        rows, p0, block = rows[inside], p0[inside], block[inside]
        q = q_start[block] + (p0 - start[block])
        q = np.where(q_reverse[block], q_size[block] - q - 1, q)
        out_chrom[rows] = q_name[block]
        out_pos[rows] = q + 1
        reverse[rows] = q_reverse[block]
    mapped = (out_pos > 0) & np.isin(out_chrom, list(PRIMARY_CHROMOSOMES))
    out_chrom[~mapped] = ""
    out_pos[~mapped] = 0
    reverse[~mapped] = False
    return out_chrom, out_pos, reverse, mapped


def _reverse_complemented(alleles, reverse, *, alternatives=False):
    """``alleles`` with the ``reverse`` rows reverse-complemented (non-ACGT kept)."""
    out = np.array(alleles, dtype=object, copy=True)
    if reverse.any():
        flipped = out[reverse]
        values, inverse = np.unique(flipped, return_inverse=True)
        def complement(value):
            if alternatives and "/" in value:
                parts = [reverse_complement(part.strip()) for part in value.split("/")]
                return "/".join(parts) if all(parts) else value
            return reverse_complement(value) or value

        mapped = np.array([complement(v) for v in values], dtype=object)
        out[reverse] = mapped[inverse]
    return out


def _allele_span(ea, oa):
    """Per row: the longest allele, and whether every allele has that length."""
    longest = np.ones(len(ea), dtype=np.int64)
    equal = np.ones(len(ea), dtype=bool)
    for k, (a, b) in enumerate(zip(ea, oa)):
        if len(a) <= 1 and len(b) <= 1:
            continue
        lengths = {len(x.strip()) for x in [a, *str(b).split("/")]
                   if x.strip()}
        longest[k] = max(lengths, default=1)
        equal[k] = len(lengths) <= 1
    return longest, equal


def _lift_multibase(chain, chrom, pos, ea, oa, new_chrom, new_pos, reverse,
                    mapped):
    """Place multibase rows by their whole allele interval, in place.

    A single-base lift of the first base lands on the wrong end of a
    multibase variant in a reversed block. An equal-length substitution is
    kept when its last base lifts to the same chromosome, strand and
    distance, and it moves to the lower lifted endpoint. An indel in a
    reversed block cannot be re-anchored without the reference sequence and
    is left unmapped, as is any row whose interval spans a chain gap.
    Returns ``(n_multibase, n_unresolved)``.
    """
    longest, equal = _allele_span(ea, oa)
    rows = np.flatnonzero(mapped & (longest > 1))
    if not rows.size:
        return 0, 0
    span = longest[rows] - 1
    end_chrom, end_pos, end_reverse, end_mapped = lift_positions(
        chain, np.asarray(chrom, dtype=object)[rows], pos[rows] + span)
    start = new_pos[rows]
    step = np.where(reverse[rows], -span, span)
    whole = (end_mapped & (end_chrom == new_chrom[rows])
             & (end_reverse == reverse[rows]) & (end_pos - start == step))
    ok = whole & (equal[rows] | ~reverse[rows])
    lower = np.where(reverse[rows], end_pos, start)
    new_pos[rows[ok]] = lower[ok]
    bad = rows[~ok]
    mapped[bad] = False
    return int(rows.size), int(bad.size)


def liftover(sumstats, source, target, *, chain=None, cache=None, opener=None):
    """Move ``sumstats`` from build ``source`` to ``target``; returns ``(lifted, log)``.

    The rows stay in place, so indices into the input remain valid. A row that
    cannot be lifted loses its identifier and coordinates and so matches
    nothing; rows without coordinates are left as they are. In reversed
    blocks the alleles are reverse-complemented, so ``beta`` keeps counting
    the same allele. A multibase row is placed by its whole allele interval
    (see ``log["n_multibase_unresolved"]`` for those that cannot be).
    I/D-coded indels on reversed blocks are unmapped because the span is
    unknown (``log["n_symbolic_indel_unresolved"]``).
    A :class:`~allelign.weights.ScoringFile` records ``target`` as its
    ``genome_build``.
    """
    source, target = normalize_build(source), normalize_build(target)
    if chain is None:
        chain = load_chain(source, target, cache=cache, opener=opener)
    pos = np.asarray(sumstats.pos, dtype=np.int64)
    has_coordinates = (pos > 0) & (_normalized(sumstats.chrom) != "")
    new_chrom, new_pos, reverse, mapped = lift_positions(chain, sumstats.chrom, pos)
    symbolic = {"I", "D", "i", "d"}
    n_symbolic = 0
    for k in np.flatnonzero(reverse):
        other = sumstats.oa[k]
        if (sumstats.ea[k] in symbolic or other in symbolic
                or ("/" in other and any(a.strip() in symbolic for a in other.split("/")))):
            mapped[k] = False
            n_symbolic += 1
    n_multibase, n_unresolved = _lift_multibase(
        chain, sumstats.chrom, pos, sumstats.ea, sumstats.oa, new_chrom,
        new_pos, reverse, mapped)
    new_chrom[~mapped] = ""
    new_pos[~mapped] = 0
    reverse[~mapped] = False
    unmapped = has_coordinates & ~mapped
    ids = np.array(sumstats.id, dtype=object, copy=True)
    ids[unmapped] = ""
    score_alleles = (isinstance(sumstats, ScoringFile)
                     or getattr(sumstats, "incomplete_other_allele", None) is not None)
    extra = {}
    if isinstance(sumstats, ScoringFile):
        extra["log"] = {**sumstats.log, "build_used": target,
                        "build_lifted_from": sumstats.genome_build or source}
    lifted = replace(sumstats, id=ids, chrom=new_chrom, pos=new_pos,
                     ea=_reverse_complemented(sumstats.ea, reverse),
                     oa=_reverse_complemented(sumstats.oa, reverse,
                                             alternatives=score_alleles),
                     **extra)
    log = {"source": source, "target": target, "n_rows": int(pos.size),
           "n_lifted": int(mapped.sum()), "n_reverse_strand": int(reverse.sum()),
           "n_unmapped": int(unmapped.sum()),
           "n_without_coordinates": int((~has_coordinates).sum()),
           "n_multibase": n_multibase,
           "n_multibase_unresolved": n_unresolved,
           "n_symbolic_indel_unresolved": n_symbolic,
           "chain": CHAIN_FILES.get((source, target), ("custom",))[0]}
    return lifted, log


_CHROM_CODES = {**{str(c): c for c in range(1, 23)}, "X": 23, "Y": 24, "MT": 25}


def _locus_keys(norm_chrom, pos):
    """Pack primary chromosomes and positions in distinct, bounded ranges."""
    codes = np.array([_CHROM_CODES.get(c, 0) for c in norm_chrom], dtype=np.int64)
    pos = np.asarray(pos, dtype=np.int64)
    stride = 10**10
    valid = (codes > 0) & (pos > 0) & (pos < stride)
    codes *= stride
    np.add(codes, pos, out=codes, where=valid)
    codes[~valid] = -1
    return codes


def _agreement(keys, reference_keys):
    """Counts of matched rows and distinct loci among sorted reference keys."""
    keys = keys[keys >= 0]
    found = np.searchsorted(reference_keys, keys)
    np.minimum(found, reference_keys.size - 1, out=found)
    matched = keys[reference_keys[found] == keys]
    return int(matched.size), int(np.unique(matched).size)


def detect_build(sumstats, variants, *, sample=50_000, cache=None, opener=None):
    """Which genome builds make ``sumstats`` agree with the ``variants`` reference.

    Up to ``sample`` rows with coordinates are compared with the reference's
    positions as they are and after each liftover. The best hypothesis must
    match at least 20 distinct loci and agree at least :data:`DETECTION_MARGIN`
    times as well as the next-best hypothesis. ``relation`` is then ``same``
    or ``differ`` (with the two builds named for ``differ``), else ``unclear``.
    The agreement fractions and counts are reported for each hypothesis. The
    two chain files are downloaded on first use. Identifiers are optional.
    """
    pos = np.asarray(sumstats.pos, dtype=np.int64)
    norm = _normalized(sumstats.chrom)
    rows = np.flatnonzero((pos > 0) & (norm != ""))
    report = {"n_tested": 0, "agreement": {}, "n_matched": {}, "n_matched_loci": {},
              "relation": "unclear",
              "sumstats_build": None, "reference_build": None}
    if rows.size > sample:
        rows = rows[np.linspace(0, rows.size - 1, sample).astype(np.int64)]
    if rows.size == 0:
        return report
    report["n_tested"] = int(rows.size)
    reference_keys = np.unique(_locus_keys(_normalized(variants.chrom),
                                           np.asarray(variants.pos, dtype=np.int64)))
    reference_keys = reference_keys[reference_keys >= 0]
    if reference_keys.size == 0:
        return report
    chrom = np.asarray(sumstats.chrom)[rows]
    counts = {"as_is": _agreement(_locus_keys(norm[rows], pos[rows]), reference_keys)}
    for source, target in CHAIN_FILES:
        chain = load_chain(source, target, cache=cache, opener=opener)
        new_chrom, new_pos, _, _ = lift_positions(chain, chrom, pos[rows])
        counts[f"{source}->{target}"] = _agreement(_locus_keys(new_chrom, new_pos), reference_keys)
    n_matched = {hypothesis: n for hypothesis, (n, _) in counts.items()}
    n_loci = {hypothesis: n for hypothesis, (_, n) in counts.items()}
    report.update(agreement={hypothesis: n / rows.size for hypothesis, n in n_matched.items()},
                  n_matched=n_matched, n_matched_loci=n_loci)
    best, second = sorted(n_matched, key=n_matched.get, reverse=True)[:2]
    if (n_loci[best] < _MIN_BUILD_MATCHES
            or n_matched[best] < DETECTION_MARGIN * n_matched[second]):
        return report
    if best == "as_is":
        report["relation"] = "same"
        return report
    source, target = best.split("->")
    report.update(relation="differ", sumstats_build=source, reference_build=target)
    return report
