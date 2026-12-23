"""LD diagnostics, pooled BED screens and independent numerical checks."""

import threading
import warnings

import numpy as np
import pytest

from allelign import Bed, ld_blocks_from_genotypes, ld_consistency_screen, loo_statistic
from allelign import ld_consistency_screen_genotypes as screen
from allelign import ldcheck
from allelign.warning_markers import LD_SCREEN_HIGH_DROP, LD_SCREEN_UNTESTED
from test_genotypes import _fileset, _ld_genotypes


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_bad_last_z_fails_before_first_read(tmp_path, monkeypatch, bad):
    bed = Bed(_fileset(tmp_path, _ld_genotypes(40, 100)))
    monkeypatch.setattr(bed, "read", lambda rows: pytest.fail("read before validation"))
    with pytest.raises(ValueError, match="non-finite"):
        screen(bed, np.arange(100), np.r_[np.zeros(99), bad], max_block=50)


def test_no_variation_in_selected_samples(tmp_path):
    G = _ld_genotypes(90, 110)
    G[:60, :3] = [-1, 0, 1]
    G[:10, 2] = -1
    G[:60, -1] = -1  # also in a block too short to enter a window
    bed = Bed(_fileset(tmp_path, G, ["1"] * 100 + ["2"] * 10), samples=np.arange(60))
    z = np.zeros(110)
    z[[0, 1, 2, -1]] = 20
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        keep, stats = screen(bed, np.arange(110), z, return_stats=True)
    assert keep.all()
    assert stats["n_tested"] == 97 and stats["n_untested"] == 13
    assert stats["n_no_variation"] == 4 and stats["n_all_missing"] == 2
    messages = [str(w.message) for w in caught]
    assert sum(LD_SCREEN_UNTESTED in msg for msg in messages) == 1
    assert any("2 all-missing" in msg for msg in messages)
    assert not any("empty slice" in msg for msg in messages)


@pytest.mark.parametrize("lead", [60, 120])
def test_strong_matched_signal_warns_without_changing_decision(tmp_path, lead):
    G = _ld_genotypes(150, 100)
    z = lead * np.corrcoef(G.T)[:, 40]
    bed = Bed(_fileset(tmp_path, G))
    with pytest.warns(RuntimeWarning, match=r"strong.*150") as w:
        keep, stats = screen(bed, np.arange(100), z, return_stats=True)
    assert len(w) == 1 and stats["n_strong_blocks"] == 1
    assert stats["n_dropped_strong"] == (~keep).sum()
    assert keep[40]
    assert stats["max_abs_z"] == pytest.approx(lead)


def test_strong_warning_boundaries_and_empty_selection(tmp_path):
    G = _ld_genotypes(1000, 60)
    bed = Bed(_fileset(tmp_path, G))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for n, lead in [(999, 30.), (1000, 60.)]:
            panel = Bed(bed.path, samples=np.arange(n))
            z = lead * np.corrcoef(G[:n].T)[:, 10]
            z[10] = lead
            keep, stats = screen(panel, np.arange(60), z, return_stats=True)
            assert keep.all() and stats["n_strong_blocks"] == (lead > 30)
        keep, stats = screen(bed, [], [], ncores=2, return_stats=True)
        assert not keep.size and stats["n_blocks"] == stats["n_tested"] == 0
    with pytest.raises(ValueError, match="ncores"):
        screen(bed, [], [], ncores=True)


def test_pooled_bed_progress_and_warning_are_aggregated(tmp_path, monkeypatch):
    G = _ld_genotypes(100, 180)
    bed = Bed(_fileset(tmp_path, G))
    idx = np.random.default_rng(42).permutation(180)
    z = np.where(idx % 2, 8., -8.)
    with pytest.warns(RuntimeWarning, match=LD_SCREEN_HIGH_DROP) as serial:
        want, counts = screen(bed, idx, z, max_block=60, return_stats=True)
    parent = threading.get_ident()
    readers, calls = [], []
    read = bed.read

    def track(rows):
        readers.append(threading.get_ident())
        return read(rows)

    def report(event):
        assert threading.get_ident() == parent
        calls.append(event)

    monkeypatch.setattr(bed, "read", track)
    with pytest.warns(RuntimeWarning, match=LD_SCREEN_HIGH_DROP) as pooled:
        keep, stats = screen(bed, idx, z, max_block=60, return_stats=True,
                             ncores=2, progress=report)
    assert len(readers) == 3 and parent not in readers
    assert [str(w.message) for w in pooled] == [str(w.message) for w in serial]
    assert len(pooled) == 1 and stats == counts
    assert calls == [dict(step="LD consistency screen", done=k, total=3, unit="block")
                     for k in (1, 2, 3)]
    np.testing.assert_array_equal(keep, want)


def test_pooled_solver_matches_serial_bytes_or_falls_back(monkeypatch):
    X = np.random.default_rng(42).standard_normal((110, 97)).astype(np.float32)
    R = X.T @ X
    for pooled, serial in zip(ldcheck._pooled_eigh()(R), ldcheck._screen_eigh(R)):
        assert pooled.tobytes() == serial.tobytes()
        assert pooled.strides == serial.strides
    monkeypatch.setattr(ldcheck, "_HAVE_SCIPY", False)
    assert ldcheck._pooled_eigh.__wrapped__() is ldcheck._screen_eigh


def test_dense_verbose_and_strong_block_warning(capsys):
    R = np.eye(60)
    R[1, 0] = R[0, 1] = .95
    z = np.zeros(60)
    z[:2] = [60, -60]
    with pytest.warns(RuntimeWarning, match="strong"):
        keep, stats = ld_consistency_screen([(R, np.arange(60))], z, rounds=2,
                                            verbose=True, return_stats=True)
    # Removing either member resolves the contradiction. Its partner then
    # has no LD neighbour to contradict it.
    assert keep[:2].sum() == 1 and stats["n_dropped_strong"] == 1
    output = capsys.readouterr().out
    assert "LD screen round 1: dropped 1, 59 remain" in output
    assert "LD screen round 2: dropped 0, 59 remain" in output
    assert "LD screen tested 60 of 60 variants" in output


def test_missing_dosages_and_read_only_input():
    G = np.array([[0, np.nan, 0, .3], [1, -1, 0, .3], [2, -1, 1, -1],
                  [-1, -1, 2, .3]], dtype=float)
    G.flags.writeable = False
    expected = np.eye(4)
    expected[0, 2] = expected[2, 0] = 1 / np.sqrt(2 * 2.75)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        (R, _), = ld_blocks_from_genotypes(G, [4], dtype=np.float64)
    np.testing.assert_allclose(R, expected, atol=1e-14)


@pytest.mark.parametrize("ridge", [.01, .5])
def test_loo_conditional_two_variant_oracle(ridge):
    rho, z = .8, np.array([3., 1.])
    v = 1 + ridge
    residual = z - rho * z[::-1] / v
    variance = v - rho**2 / v
    stat, t = loo_statistic([[1., rho], [rho, 1.]], z, ridge=ridge)
    np.testing.assert_allclose(stat, residual**2 / variance, rtol=2e-6)
    np.testing.assert_allclose(t, residual / variance, rtol=2e-6)
