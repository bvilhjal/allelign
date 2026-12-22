"""PLINK 1 ``.bed`` genotypes, read by variant, and the LD screen against them.

An LD reference is often a PLINK fileset rather than a precomputed matrix.
:class:`Bed` reads selected variants as ``int8`` allele counts (``-1`` for a
missing call) without touching the rest of the file, and
:func:`ld_consistency_screen_genotypes` runs the split-half screen one block at
a time per worker, so LD storage is independent of genome length.
"""

from __future__ import annotations

import os
import warnings

import numpy as np

from ._common import integer_at_least, validate_boolean, validate_seed
from .ldcheck import (DEFAULT_ROUNDS, DEFAULT_SPLIT_HALF_EIGENVALUE_FLOOR,
                      DEFAULT_THRESHOLD, DEFAULT_WINDOW, MIN_WINDOW,
                      _run_screen, chromosome_blocks)

__all__ = ["Bed", "ld_consistency_screen_genotypes", "read_sample_list"]

_MAGIC = b"\x6c\x1b\x01"                 # PLINK 1, variant-major
# 2-bit code -> count of the .bim's first allele (A1): 00 hom A1, 01 missing,
# 10 het, 11 hom A2. Sample k of a byte sits in bits 2k..2k+1.
_CODE_TO_COUNT = np.array([2, -1, 1, 0], dtype=np.int8)
_BYTE_TO_COUNTS = _CODE_TO_COUNT[(np.arange(256)[:, None] >> (2 * np.arange(4))) & 3]
# The same table as one word per byte: a whole-panel read is one gather per
# byte, viewed back as four int8 counts.
_BYTE_TO_WORD = np.ascontiguousarray(_BYTE_TO_COUNTS).view(np.uint32).reshape(256)


def _prefix(path):
    path = os.fspath(path)
    for ext in (".bed", ".bim", ".fam"):
        if path.endswith(ext):
            return path[: -len(ext)]
    return path


def _read_fam(path):
    """``(fid, iid)`` object arrays from a ``.fam``."""
    fids, iids = [], []
    with open(path) as fh:
        for line_no, line in enumerate(fh, start=1):
            f = line.split()
            if not f:
                continue
            if len(f) < 2:
                raise ValueError(f"{path}: line {line_no} has no IID column")
            fids.append(f[0])
            iids.append(f[1])
    return np.array(fids, dtype=object), np.array(iids, dtype=object)


def read_sample_list(path):
    """Samples from a PLINK ``--keep``-style file.

    A two-column line gives an ``(FID, IID)`` pair, as PLINK reads it; a
    one-column line gives a bare IID. :class:`Bed` matches pairs on both
    fields and refuses a bare IID that names several ``.fam`` families.
    """
    out = []
    with open(path) as fh:
        for line in fh:
            f = line.split()
            if f and not f[0].startswith("#"):
                out.append((f[0], f[1]) if len(f) > 1 else f[0])
    return out


class Bed:
    """A PLINK 1 fileset: ``prefix.bed`` with its ``.bim`` and ``.fam``.

    ``variants`` (the ``.bim`` table) is read on construction unless given.
    ``samples`` restricts reads to some ``.fam`` rows: ``(FID, IID)`` pairs,
    IIDs (strings; refused when an IID occurs in more than one family), row
    indices, or a boolean mask -- for instance one ancestry of a mixed panel.
    Genotypes are read on demand.
    """

    def __init__(self, path, *, variants=None, samples=None):
        from .variants import read_bim
        prefix = _prefix(path)
        self.path = prefix + ".bed"
        self.variants = read_bim(prefix + ".bim") if variants is None else variants
        self.fid, self.iid = _read_fam(prefix + ".fam")
        self.n_variants = len(self.variants)
        n_fam = self.iid.size
        if n_fam == 0:
            raise ValueError(f"{prefix}.fam lists no samples")
        self._rows = self._sample_rows(samples, n_fam, prefix)
        self.n_samples = n_fam if self._rows is None else int(self._rows.size)
        self._n_fam = n_fam
        self._stride = (n_fam + 3) // 4
        with open(self.path, "rb") as fh:
            if fh.read(3) != _MAGIC:
                raise ValueError(f"{self.path}: not a variant-major PLINK 1 .bed")
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
        expected = 3 + self._stride * self.n_variants
        if size != expected:
            raise ValueError(
                f"{self.path}: {size - 3} genotype bytes, expected {expected - 3} "
                f"for {self.n_variants} variants x {n_fam} samples")

    def read(self, variant_idx=None):
        """Allele counts of the ``.bim``'s A1, ``(n_samples, n_selected)`` int8.

        ``variant_idx`` selects rows of the ``.bim`` (``None``: all of them);
        consecutive rows are read in one call. ``-1`` marks a missing call.
        """
        if variant_idx is None:
            idx = np.arange(self.n_variants, dtype=np.int64)
        else:
            idx = np.asarray(variant_idx, dtype=np.int64).reshape(-1)
            if idx.size and (idx.min() < 0 or idx.max() >= self.n_variants):
                raise ValueError("variant_idx is out of range")
        raw = np.empty((idx.size, self._stride), dtype=np.uint8)
        with open(self.path, "rb") as fh:
            start = 0
            for stop in np.append(np.flatnonzero(np.diff(idx) != 1) + 1, idx.size):
                if stop == start:
                    continue
                fh.seek(3 + int(idx[start]) * self._stride)
                count = int(stop - start) * self._stride
                if fh.readinto(raw[start:stop].reshape(-1)) != count:
                    raise ValueError(f"{self.path}: truncated genotype data")
                start = stop
        if self._rows is None:
            counts = _BYTE_TO_WORD[raw].view(np.int8)[:, :self._n_fam]
            return np.ascontiguousarray(counts.T)
        # Decode only the selected samples' two-bit codes, 256 samples at a
        # time, so no decoded matrix of the unselected samples is built.
        rows = self._rows
        byte = rows >> 2
        shift = ((rows & 3) << 1).astype(np.uint8)
        out = np.empty((rows.size, idx.size), dtype=np.int8)
        for t in range(0, rows.size, 256):
            codes = raw[:, byte[t:t + 256]]
            codes >>= shift[t:t + 256]
            codes &= 3
            out[t:t + 256] = _CODE_TO_COUNT[codes].T
        return out

    def _sample_rows(self, samples, n_fam, prefix):
        if samples is None:
            return None
        if not isinstance(samples, np.ndarray):
            samples = list(samples)
            if any(isinstance(s, (tuple, list)) for s in samples):
                return self._named_rows(samples, prefix)
        samples = np.asarray(samples)
        if samples.dtype == bool:
            if samples.shape != (n_fam,):
                raise ValueError(f"a sample mask needs {n_fam} entries")
            rows = np.flatnonzero(samples)
        elif samples.dtype.kind in "iu":
            rows = np.unique(samples.astype(np.int64))
            if rows.size and (rows[0] < 0 or rows[-1] >= n_fam):
                raise ValueError("sample index out of range")
        else:
            # Bare IIDs, or an (n, 2) array of FID/IID pairs.
            return self._named_rows(samples.tolist(), prefix)
        if rows.size == 0:
            raise ValueError("the sample selection keeps no samples")
        return rows

    def _named_rows(self, samples, prefix):
        """``.fam`` rows for ``(FID, IID)`` pairs and bare IIDs."""
        pairs, iids = set(), set()
        for s in samples:
            if isinstance(s, (tuple, list)):
                if len(s) != 2:
                    raise ValueError("a sample pair must be (FID, IID)")
                pairs.add((str(s[0]), str(s[1])))
            else:
                iids.add(str(s))
        if iids:
            families = {}
            for fid, iid in zip(self.fid.tolist(), self.iid.tolist()):
                if iid in iids:
                    families.setdefault(iid, set()).add(fid)
            shared = sorted(i for i, f in families.items() if len(f) > 1)
            if shared:
                raise ValueError(
                    f"{len(shared):,} requested IIDs occur in more than one "
                    f"family of {prefix}.fam (e.g. {shared[0]!r}); give "
                    "FID IID pairs")
        found = set()
        rows = []
        for r, (fid, iid) in enumerate(zip(self.fid.tolist(), self.iid.tolist())):
            if (fid, iid) in pairs:
                rows.append(r)
                found.add((fid, iid))
            elif iid in iids:
                rows.append(r)
                found.add(iid)
        missing = len(pairs) + len(iids) - len(found)
        if missing:
            warnings.warn(f"{missing:,} requested samples are not in "
                          f"{prefix}.fam", RuntimeWarning, stacklevel=4)
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size == 0:
            raise ValueError("the sample selection keeps no samples")
        return rows


def _block_seed(seed, block):
    """An independent 32-bit seed for one block, fixed by ``(seed, block)``."""
    return int(np.random.SeedSequence([seed, block]).generate_state(1)[0])


def ld_consistency_screen_genotypes(bed, var_index, z, *, n_eff=None, max_block=2000,
                                    seed=0, ncores=1, progress=None, return_stats=False,
                                    rounds=DEFAULT_ROUNDS, window=DEFAULT_WINDOW,
                                    threshold=DEFAULT_THRESHOLD,
                                    eigenvalue_floor=DEFAULT_SPLIT_HALF_EIGENVALUE_FLOOR,
                                    verbose=False, progress_label="LD consistency screen",
                                    stats_out=None, _eigh=None, _warning_stacklevel=2):
    """The split-half LD screen with LD computed from reference genotypes.

    ``z[i]`` is the z-score of ``bed`` row ``var_index[i]`` (each row at most
    once), on the ``.bim``'s A1 -- what :func:`allelign.harmonize` returns as
    ``var_index`` and ``beta / se``. Pass its ``n_eff`` too where sample sizes
    vary (see :func:`allelign.ld_consistency_screen`). Each chromosome, in ``.bim`` order, is
    cut into near-equal blocks of at most ``max_block`` variants; every block's
    correlation matrix is formed from the genotypes, screened with
    :func:`allelign.ld_consistency_screen` and released. With ``ncores > 1``
    use a reentrant BLAS pinned to one thread and budget one block per worker.
    The splits depend only on ``(seed, block number)``. The caller receives
    progress in block order.

    With ``return_stats``, ``n_tested`` requires both a window and variation
    in the selected samples. The other rows are kept as ``n_untested``.
    ``n_no_variation`` counts invariant rows across *all* blocks, including
    ``n_all_missing`` rows with no calls. These can also be in short blocks.

    ``max_abs_z`` is over all rows. ``n_strong_blocks`` counts screened blocks
    with |z| > 30 and ``n_dropped_strong`` counts drops in those blocks.
    Regularisation can flag genuine associations even with exact LD. Check
    these calls, especially with a small or mismatched panel. The warning
    thresholds do not change the keep mask.
    """
    if not isinstance(bed, Bed):
        raise TypeError("bed must be an allelign.Bed")
    var_index = np.asarray(var_index, dtype=np.int64).reshape(-1)
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    if z.shape != var_index.shape:
        raise ValueError("z and var_index must have the same length")
    if not np.isfinite(z).all():
        raise ValueError("z contains non-finite values; filter them first")
    validate_boolean(return_stats=return_stats)
    if var_index.size and (var_index.min() < 0
                           or var_index.max() >= bed.n_variants):
        raise ValueError("var_index is out of range for the .bed")
    if np.unique(var_index).size != var_index.size:
        raise ValueError("var_index must name each .bed row at most once")
    max_block = integer_at_least("max_block", max_block, MIN_WINDOW)
    seed = validate_seed(seed)
    seed = 0 if seed is None else seed

    order = np.argsort(var_index, kind="stable")
    rows = var_index[order]
    sizes = chromosome_blocks(np.asarray(bed.variants.chrom, dtype=object)[rows],
                              max_size=max_block) if rows.size else []
    specs, start = [], 0
    for size in sizes:
        sl = slice(start, start + size)
        specs.append((rows[sl], order[sl], None))
        start += size
    keep, stats = _run_screen(
        specs, z, z.size, rounds=rounds, window=window, threshold=threshold,
        eigenvalue_floor=eigenvalue_floor, seed=seed, ncores=ncores,
        verbose=verbose, progress=progress, progress_label=progress_label,
        stats_out=stats_out, eigh=_eigh, bed=bed, n_eff=n_eff,
        warning_stacklevel=_warning_stacklevel + 1)
    return (keep, stats) if return_stats else keep
