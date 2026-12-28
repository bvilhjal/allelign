"""Private internals of the split-half screen: window cache and precision LOO.

These tests exercise ``allelign.ldcheck`` private names directly: the
``_SplitHalfWindows`` cache's retain/budget behaviour, the fused low-rank
widening in ``_window_ld``, the ``_precision_factor``/``_precision_apply``
confirmation operator on ill-posed windows, and the NumPy ``SeedSequence``
spawn prefix the round schedule relies on. Public ``ld_consistency_screen``
contract tests live in ``test_ldcheck_qc.py``.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import pytest

import allelign.ldcheck as ldcheck
from allelign.ldcheck import (
    DEFAULT_LOO_EIGENVALUE_FLOOR,
    DEFAULT_LOO_RIDGE,
    DEFAULT_PRIVATE_Z_RATIO,
    DEFAULT_THRESHOLD,
    _precision_apply,
    _split_half_tiles,
    _window_ld,
)


def _ar1_corr(m, rho):
    """AR(1) correlation matrix: R[i, j] = rho ** |i - j|."""
    idx = np.arange(m)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def _ar1_blocks(k=400, blocks=2, rho=0.9, seed=0, flips=(), effects=()):
    """AR(1) blocks, z ~ N(R b, R), with planted flips and true effects."""
    rng = np.random.default_rng(seed)
    R = _ar1_corr(k, rho)
    chol = np.linalg.cholesky(R + 1e-8 * np.eye(k))
    out, z = [], []
    for b in range(blocks):
        beta = np.zeros(k)
        for pos, amp in effects:
            beta[pos] = amp
        zb = R @ beta + chol @ rng.standard_normal(k)
        for pos in flips:
            zb[pos] = -zb[pos] - 8.0
        out.append((R.astype(np.float32), np.arange(b * k, (b + 1) * k)))
        z.append(zb)
    return out, np.concatenate(z)


def _screen(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return ldcheck.ld_consistency_screen(*args, **kwargs)


def _counting(monkeypatch, name):
    calls = []
    real = getattr(ldcheck, name)
    monkeypatch.setattr(ldcheck, name, lambda *a, **kw: calls.append(1) or real(*a, **kw))
    return calls


def _indefinite_window(m=400, rho=0.9, seed=0):
    """A near-singular LD window, floored, and its indefinite int8 round-trip."""
    rng = np.random.default_rng(seed)
    i = np.arange(m)
    chol = np.linalg.cholesky(
        rho ** np.abs(i[:, None] - i[None, :]) + 1e-8 * np.eye(m))
    # Fewer samples than variants: R is singular by construction, as a real
    # reference block computed from a finite panel is.
    Z = rng.normal(size=(m // 2, m)) @ chol.T
    Z -= Z.mean(0)
    Z /= Z.std(0)
    R = (Z.T @ Z) / Z.shape[0]
    w, V = np.linalg.eigh(R)
    R = (V * np.maximum(w, 1e-3)) @ V.T
    d = np.sqrt(np.diag(R))
    R /= np.outer(d, d)
    return R, np.rint(R * 127.0) / 127.0


@dataclass
class _LowRank:
    """Minimal low-rank block: the attributes ``_window_ld`` reads."""
    U: np.ndarray
    residual_diag: np.ndarray
    scale: float = 1.0


def _lowrank(U, m, scale=1.0, residual_diag=None):
    """A low-rank block; computes the residual when it is not given."""
    U = np.asarray(U)
    if residual_diag is None:
        norm2 = scale * scale * (U.astype(np.float64) ** 2).sum(1)
        max_norm2 = float(norm2.max(initial=0.0))
        if max_norm2 > 1.0:
            scale = scale / np.sqrt(max_norm2)
            norm2 = scale * scale * (U.astype(np.float64) ** 2).sum(1)
        residual_diag = 1.0 - norm2
    return _LowRank(U, residual_diag, scale)


def _widened_the_old_way(block, local):
    factor = (np.asarray(block.U)[local].astype(np.float32)
              * np.float32(block.scale))
    out = factor @ factor.T
    out[np.diag_indices(len(local))] += np.asarray(
        block.residual_diag, dtype=np.float32)[local]
    return out


def test_only_windows_the_next_round_tiles_are_kept(monkeypatch):
    blocks, z = _ar1_blocks(blocks=1, seed=4)
    R, idx = blocks[0]
    cache = ldcheck._SplitHalfWindows(R, None)
    live = np.arange(idx.size)
    first = _split_half_tiles(live, 100)
    got = [cache.get(local) for local in first]
    assert len(cache._entries) == 4
    # Cached entries are the arrays first computed; values are _window_ld's.
    for local, entry in zip(first, got):
        assert cache.get(local) is entry
        np.testing.assert_array_equal(entry[0], _window_ld(R, local))
    # Dropping variant 250 changes only the third window: the last one slides
    # back to the same 300..399.
    after = np.delete(live, 250)
    second = _split_half_tiles(after, 100)
    cache.retain(second)
    assert len(cache._entries) == 3
    assert [cache.get(local) is got[i] for i, local in zip((0, 1, 2, 3), second)] \
        == [True, True, False, True]
    assert len(cache._entries) == 4          # the new third window joins
    assert cache._charged == sum(cost for _, cost in cache._entries.values())
    cache.retain([])
    assert cache._entries == {} and cache._charged == 0


def test_the_cache_stays_within_its_byte_budget(monkeypatch):
    blocks, z = _ar1_blocks(blocks=1, seed=5)
    R, idx = blocks[0]
    one = 2 * 100 * 100 * 4 + 16 * 100
    monkeypatch.setattr(ldcheck, "_SPLIT_HALF_CACHE_BYTES", int(2.5 * one))
    cache = ldcheck._SplitHalfWindows(R, None)
    tiles = _split_half_tiles(np.arange(idx.size), 100)
    entries = [cache.get(local) for local in tiles]
    assert len(cache._entries) == 2 and cache._charged == 2 * one
    # Over budget: computed and returned, but not kept.
    assert cache.get(tiles[3]) is not entries[3]
    np.testing.assert_array_equal(cache.get(tiles[3])[0], entries[3][0])
    windows = _counting(monkeypatch, "_window_ld")
    keep = _screen(blocks, z, rounds=4, window=100, seed=1)
    assert keep.all() and len(windows) == 4 + 3 * 2


@pytest.mark.parametrize("kind", ["int8", "float32", "float64"])
def test_fused_widening_is_bit_identical(kind):
    rng = np.random.default_rng(7)
    k, r = 300, 70
    if kind == "int8":
        U = rng.integers(-127, 128, (k, r), dtype=np.int8)
        scale = 0.9 / (127 * np.sqrt(r))
        lr = _lowrank(U, k, scale=scale)
        assert np.float64(np.float32(lr.scale)) != lr.scale   # the cast matters
    else:
        U = (rng.standard_normal((k, r)) / np.sqrt(2.0 * r)).astype(kind)
        lr = _lowrank(U, k, residual_diag=1 - (U.astype(float) ** 2).sum(1))
    local = np.sort(rng.choice(k, 120, replace=False))
    got = _window_ld(lr, local)
    want = _widened_the_old_way(lr, local)
    assert got.dtype == want.dtype == np.float32
    assert got.tobytes() == want.tobytes()


def test_low_rank_windows_read_only_their_rows():
    """A packed factor has a shape and row indexing; decoding it all is avoided."""
    class Packed:
        def __init__(self, U):
            self.full, self.shape = U, U.shape

        def __getitem__(self, rows):
            return self.full[rows]

        def __array__(self, dtype=None, copy=None):
            raise AssertionError("the whole factor was decoded")

    U = np.random.default_rng(8).standard_normal((40, 5)).astype(np.float32) / 8
    block = _lowrank(U, 40, residual_diag=1 - (U.astype(float) ** 2).sum(1))
    packed = _LowRank(Packed(U), block.residual_diag, block.scale)
    local = np.arange(3, 23, 2)
    assert ldcheck._block_size(packed) == 40
    np.testing.assert_array_equal(_window_ld(packed, local), _widened_the_old_way(block, local))


def test_a_drop_evicts_the_window_it_retired(monkeypatch):
    """With room for one tiling, the re-tiled window replaces the stale one."""
    blocks, z = _ar1_blocks(blocks=1, seed=6, flips=(250,))
    one = 2 * 100 * 100 * 4 + 16 * 100
    monkeypatch.setattr(ldcheck, "_SPLIT_HALF_CACHE_BYTES", 4 * one)
    windows = _counting(monkeypatch, "_window_ld")
    keep = _screen(blocks, z, rounds=4, window=100, seed=1)
    assert np.flatnonzero(~keep).tolist() == [250]
    # Round 1 forms four windows and drops only 250. Round 2
    # forms the new third window in the evicted one's place (the last still
    # slides back to 300..399); rounds 3 and 4 form nothing.
    assert len(windows) == 5


def test_rounds_are_spawned_so_a_shorter_run_is_a_prefix():
    """The partitions of a shorter run are the first ones of a longer run."""
    parent = np.random.SeedSequence(12).spawn(1)[0]
    three = [s.generate_state(4).tolist()
             for s in np.random.SeedSequence(12).spawn(1)[0].spawn(3)]
    four = [s.generate_state(4).tolist() for s in parent.spawn(4)]
    assert three == four[:3]


def test_precision_loo_is_the_confirmation_operator_on_an_ill_posed_window():
    """The confirmation stage inverts the floored full-window precision."""
    R, q = _indefinite_window()
    lo = float(np.linalg.eigvalsh(q).min())
    assert lo < -0.01, "int8 window should be indefinite"
    rng = np.random.default_rng(1)
    z = rng.normal(size=R.shape[0])

    stat, tvec = _precision_apply(ldcheck._precision_factor(
        q, DEFAULT_LOO_RIDGE, DEFAULT_LOO_EIGENVALUE_FLOOR,
        eigh=ldcheck._screen_eigh), z)
    assert np.all(np.isfinite(stat)) and np.all(np.isfinite(tvec))
    assert np.all(stat >= 0.0), "T_j is a squared residual over a positive Omega_jj"

    # The repair engaged: the shift exceeds the requested ridge on this window.
    shift = ldcheck._ridge_for_floor(lo, DEFAULT_LOO_RIDGE,
                                     DEFAULT_LOO_EIGENVALUE_FLOOR)
    assert shift > DEFAULT_LOO_RIDGE

    # The shift is rounded up to _SHIFT_GRID, so a float32 eigh and a float64
    # eigh of the same block may land one grid step apart -- never more.
    w32 = np.linalg.eigh(np.asarray(q, dtype=np.float32))[0]
    shift32 = ldcheck._ridge_for_floor(float(w32.min()), DEFAULT_LOO_RIDGE,
                                       DEFAULT_LOO_EIGENVALUE_FLOOR)
    assert abs(shift32 - shift) <= ldcheck._SHIFT_GRID + 1e-12

    # The operator, formed explicitly: Omega = (R + shift I)^-1.
    omega = np.linalg.inv(np.asarray(q, dtype=np.float64)
                          + shift32 * np.eye(len(z)))
    expect_t = omega @ z
    expect = (expect_t ** 2) / np.diag(omega)
    np.testing.assert_allclose(tvec, expect_t, rtol=1e-3, atol=4e-3)
    np.testing.assert_allclose(stat, expect, rtol=5e-3, atol=1e-3)

    # And the clip is *not* what this computes: on an indefinite window the
    # two differ materially.
    w, V = np.linalg.eigh(np.asarray(q, dtype=np.float64))
    clipped = np.linalg.inv((V * np.maximum(w, DEFAULT_LOO_EIGENVALUE_FLOOR)) @ V.T
                            + DEFAULT_LOO_RIDGE * np.eye(len(z)))
    clip_stat = ((clipped @ z) ** 2) / np.diag(clipped)
    assert not np.allclose(stat, clip_stat, rtol=5e-3, atol=1e-3)


def test_precision_loo_floor_stops_an_int8_window_manufacturing_drops():
    """The floor is what makes T_j well posed, not merely less noisy."""

    R, q = _indefinite_window()
    m = R.shape[0]
    rng = np.random.default_rng(7)
    w, V = np.linalg.eigh(R)
    # z drawn from the LD itself: the null the screen is calibrated against.
    z = (V * np.sqrt(np.maximum(w, 0.0))) @ rng.normal(size=m)

    def n_dropped(matrix, floor):
        stat, tvec = _precision_apply(
            ldcheck._precision_factor(matrix, DEFAULT_LOO_RIDGE, floor,
                                      eigh=ldcheck._screen_eigh), z)
        private = np.abs(tvec) <= DEFAULT_PRIVATE_Z_RATIO * np.abs(tvec * 0 + z)
        return int(np.count_nonzero((stat > DEFAULT_THRESHOLD) & ~private))

    # float32-scale input is fine either way; int8 needs the floor.
    assert n_dropped(R, DEFAULT_LOO_EIGENVALUE_FLOOR) == 0
    assert n_dropped(q, DEFAULT_LOO_EIGENVALUE_FLOOR) == 0

    # What makes the unfloored statistic ill-posed rather than merely noisy:
    # inverting an indefinite window gives negative Omega_jj, so T_j is a
    # squared residual divided by a negative number. The floored path cannot.
    k = len(z)
    naive = np.array(q, dtype=np.float64)
    naive.flat[::k + 1] += DEFAULT_LOO_RIDGE
    naive_diag = np.diag(np.linalg.inv(naive))
    assert naive_diag.min() < 0.0, (
        "an indefinite window should give a negative precision diagonal; "
        f"min was {naive_diag.min():.4g}")

    w_q, V_q = np.linalg.eigh(q)
    shift = ldcheck._ridge_for_floor(float(w_q.min()), DEFAULT_LOO_RIDGE,
                                     DEFAULT_LOO_EIGENVALUE_FLOOR)
    raised_diag = (V_q * V_q) @ (1.0 / (w_q + shift))
    assert raised_diag.min() > 0.0


def test_precision_loo_keeps_a_genuinely_inconsistent_variant_flagged():
    """The floor must not buy calibration by losing sensitivity."""

    R, q = _indefinite_window()
    m = R.shape[0]
    rng = np.random.default_rng(3)
    w, V = np.linalg.eigh(R)
    z = (V * np.sqrt(np.maximum(w, 0.0))) @ rng.normal(size=m)
    # Plant an unambiguous inconsistency: a large z against its neighbours.
    j = m // 2
    z[j] = -np.sign(z[j] or 1.0) * 30.0

    for matrix, tag in ((R, "float"), (q, "int8")):
        stat, _t = _precision_apply(ldcheck._precision_factor(
            matrix, DEFAULT_LOO_RIDGE, DEFAULT_LOO_EIGENVALUE_FLOOR,
            eigh=ldcheck._screen_eigh), z)
        assert stat[j] > DEFAULT_THRESHOLD, (tag, stat[j])


# --- unequal sample sizes ---------------------------------------------------
def _nested_null(L, n, rng):
    """Null z whose noise covariance is R_ij min(N) / sqrt(N_i N_j)."""
    levels = np.unique(n)
    z = np.zeros(n.size)
    for lower, upper in zip(np.r_[0.0, levels[:-1]], levels):
        z += (np.sqrt(upper - lower) * (L @ rng.standard_normal(n.size))
              * (n >= upper))
    return z / np.sqrt(n)


def _lead_at_a_larger_n(k=400, rho=0.95, seed=0):
    """An effect at variant 200, which has twice the N of its neighbours."""
    R = _ar1_corr(k, rho)
    n = np.full(k, 1e5)
    n[200] = 2e5
    z = np.sqrt(n) * 0.045 * R[:, 200]
    z += _nested_null(np.linalg.cholesky(R), n, np.random.default_rng(seed))
    return [(R.astype(np.float32), np.arange(k))], R, n, z


def test_one_sample_size_per_window_changes_nothing():
    blocks, z = _ar1_blocks(flips=(30, 300), effects=((200, 20.0),))
    expected = _screen(blocks, z)
    assert not expected.all()
    for n in (np.full(z.size, 5e4), np.repeat([2e4, 3e5], z.size // 2)):
        np.testing.assert_array_equal(_screen(blocks, z, n_eff=n), expected)


def test_a_lead_at_a_larger_n_is_kept_and_its_flipped_neighbour_dropped():
    blocks, _, n, z = _lead_at_a_larger_n()
    assert not _screen(blocks, z)[200]
    for scale in (1.0, 7.0):
        assert _screen(blocks, z, n_eff=scale * n)[200]
    z[205] = -z[205]
    keep = _screen(blocks, z, n_eff=n)
    assert keep[200] and not keep[205]


def test_n_eff_reaches_every_route_and_each_trait():
    blocks, R, n, z = _lead_at_a_larger_n()
    one = _screen(blocks, z, n_eff=n)
    np.testing.assert_array_equal(
        one, _screen(blocks, z * np.sqrt(np.median(n) / n)))
    both = _screen(blocks, np.column_stack([z, z]),
                   n_eff=np.column_stack([n, np.full(n.size, 1e5)]))
    np.testing.assert_array_equal(both, np.column_stack([one, _screen(blocks, z)]))
    np.testing.assert_array_equal(
        _screen(blocks, np.column_stack([z, z]), n_eff=n), np.column_stack([one, one]))
    rows = np.arange(0, n.size, 2)
    half = [(R[np.ix_(rows, rows)].astype(np.float32), np.arange(rows.size))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        np.testing.assert_array_equal(
            ldcheck.ld_consistency_screen_selected(blocks, rows, z[rows], n_eff=n[rows]),
            _screen(half, z[rows], n_eff=n[rows]))


def test_a_missing_n_takes_the_median_and_a_wrong_shape_is_refused():
    n = np.array([1e4, np.nan, 3e4, 2e4, 0.0, np.inf])
    np.testing.assert_array_equal(ldcheck._check_n_eff(n, (6,)),
                                  [1e4, 2e4, 3e4, 2e4, 2e4, 2e4])
    assert ldcheck._check_n_eff(np.full(6, np.nan), (6,)) is None
    assert np.isnan(n[1])
    blocks, z = _ar1_blocks()
    with pytest.raises(ValueError, match="n_eff has shape"):
        _screen(blocks, z, n_eff=np.ones(3))


def test_only_incomplete_columns_with_known_n_need_a_median(monkeypatch):
    n = np.array([[10., 20., np.nan], [11., 0., -1.], [12., 40., np.inf]])
    calls = []
    median = np.median
    monkeypatch.setattr(np, "median", lambda a: calls.append(a.copy()) or median(a))
    got = ldcheck._check_n_eff(n, n.shape)
    np.testing.assert_array_equal(got, [[10., 20., 1.], [11., 30., 1.], [12., 40., 1.]])
    assert not np.shares_memory(got, n)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], [20., 40.])


def test_no_neighbours_share_the_veto_without_factoring(monkeypatch):
    m = 60
    z = np.zeros((m, 2))
    z[0] = [8., -9.]
    masks = _counting(monkeypatch, "_window_has_neighbor")
    factors = _counting(monkeypatch, "_precision_factor")
    keep = ldcheck.ld_consistency_screen([(np.eye(m), np.arange(m))], z)
    assert keep.all()
    assert len(masks) == 1 and not factors
