"""Split-half confirmation must retest the neighbours of a discordant tag."""

import numpy as np
import pytest

from allelign import ldcheck


def _ar1(m):
    rows = np.arange(m)
    return .95 ** np.abs(rows[:, None] - rows)


@pytest.mark.parametrize("q", [1., 5.])
@pytest.mark.parametrize("signal", [10., 30.])
@pytest.mark.filterwarnings("ignore:LD-consistency screen found strong signals")
def test_preserves_the_lead_beside_a_flipped_tag(q, signal):
    # Nested samples: the tag has 1/q of the lead's N. Flip its observed z,
    # including the noise. Every other row, including the lead, is correct.
    m, tag, reps = 52, 26, 128
    r = _ar1(m)
    blocks = [(r, np.arange(i*m, (i+1)*m)) for i in range(reps)]
    noise = np.array([np.random.default_rng(s).standard_normal(m + 1)
                      for s in range(reps)])
    z = noise[:, :m] @ np.linalg.cholesky(r).T
    z[:, tag] = z[:, tag] / np.sqrt(q) + np.sqrt(1 - 1/q) * noise[:, m]
    n = np.full(m, 1e5)
    n[tag] /= q
    z += signal * r[:, tag-1] * np.sqrt(n / n[0])
    z[:, tag] *= -1
    keep = ldcheck.ld_consistency_screen(
        blocks, z.ravel(), n_eff=np.tile(n, reps), seed=300).reshape(reps, m)
    assert not keep[:, tag].any()
    assert keep[:, tag-1].all()
    assert (~keep).sum() == reps


def test_winner_must_itself_fail_the_split():
    r = _ar1(60)
    z = np.zeros(60)
    z[[10, 40]] = [20., 12.]
    # Both pass the LOO threshold. A split flag at 40 cannot implicate
    # either row if the larger residual at 10 was not flagged.
    stat, _ = ldcheck.loo_statistic(r, z)
    assert stat.argmax() == 10 and stat[40] > ldcheck.DEFAULT_THRESHOLD
    assert not ldcheck._confirmed_drops(
        r, z, np.array([40]), ldcheck.DEFAULT_THRESHOLD).size


def test_private_winner_vetoes_even_an_opposed_pair():
    r = np.eye(4)
    r[0, 1] = r[1, 0] = .25
    r[2, 3] = r[3, 2] = .9
    z = np.array([50., 10., 5., -5.])
    assert not ldcheck._confirmed_drops(
        r, z, np.arange(4), ldcheck.DEFAULT_THRESHOLD).size


@pytest.mark.parametrize("m", [50, 51])
def test_overlapping_tail_waits_for_a_live_window(m):
    # At 51 the second tile still contains row 25 from the first. At 50
    # there is only one tile, and after one drop it is too short to test.
    z = np.zeros(m)
    z[[25, -1]] = [-8., -20.]
    keep, stats = ldcheck.ld_consistency_screen(
        [(_ar1(m), np.arange(m))], z, window=50, return_stats=True)
    assert stats["per_round"] == [1, m - 50, 0, 0]
    np.testing.assert_array_equal(np.flatnonzero(~keep), [49] if m == 50 else [25, 50])


@pytest.mark.parametrize("tags", [[51, 52], [10, 35, 60, 85]])
def test_retests_survivors_after_each_removal(tags):
    r = _ar1(104)
    z = 10 * r[:, np.array(tags) - 1].sum(axis=1)
    z[tags] *= -1
    keep, stats = ldcheck.ld_consistency_screen(
        [(r, np.arange(z.size))], z, return_stats=True)
    np.testing.assert_array_equal(np.flatnonzero(~keep), tags)
    assert max(stats["per_round"]) == 1


@pytest.mark.parametrize("tags, leads", [
    ([52, 53, 54, 55, 56], [51]),
    ([9, 30, 51, 72, 93], [8, 29, 50, 71, 92]),
])
def test_five_flips_and_allele_recoding(tags, leads):
    rows = np.arange(104)
    r = _ar1(rows.size)
    clean = 10 * r[:, leads].sum(axis=1)
    z = clean.copy()
    z[tags] *= -1
    # Switching the counted allele changes both the z and the LD signs.
    signs = np.random.default_rng(42).choice([-1., 1.], rows.size)
    for sign in (np.ones_like(signs), signs):
        blocks = [(r * np.outer(sign, sign), rows)]
        both = np.column_stack((sign * z, sign * clean))
        keep, stats = ldcheck.ld_consistency_screen(blocks, both, return_stats=True)
        np.testing.assert_array_equal(np.flatnonzero(~keep[:, 0]), tags)
        assert keep[:, 1].all()
        assert stats[0]["per_round"] == [1, 1, 1, 1, 1, 0]
        assert stats[1]["per_round"] == [0] * ldcheck.DEFAULT_ROUNDS


def test_retesting_is_bounded_and_short_runs_keep_their_budget(monkeypatch):
    rows = np.arange(200)
    r = _ar1(rows.size)
    tags = np.arange(10, 200, 20)
    z = 10 * r[:, tags - 1].sum(axis=1)
    z[tags] *= -1
    # Explicit short run keeps its exact budget; default rounds=4 continues to
    # catch all 10 flips cleanly without hitting the 64-round cap.
    keep1, stats1 = ldcheck.ld_consistency_screen(
        [(r, rows)], z, rounds=1, return_stats=True)
    assert stats1["per_round"] == [1]
    assert (~keep1[tags]).sum() == 1

    keep4, stats4 = ldcheck.ld_consistency_screen(
        [(r, rows)], z, rounds=4, return_stats=True)
    assert (~keep4[tags]).sum() == 10 and keep4[np.setdiff1d(rows, tags)].all()
    assert stats4["per_round"] == [1] * 10 + [0]

    # When auto-continuation hits the cap while still dropping, it warns.
    monkeypatch.setattr(ldcheck, "_RETEST_LIMIT", 6)
    with pytest.warns(RuntimeWarning, match="retest cap"):
        keep_cap, stats_cap = ldcheck.ld_consistency_screen(
            [(r, rows)], z, rounds=4, return_stats=True)
    assert stats_cap["per_round"] == [1] * 6
    with pytest.warns(RuntimeWarning, match="7-round retest cap"):   # a budget above the limit
        ldcheck.ld_consistency_screen([(r, rows)], z, rounds=7)
    assert (~keep_cap[tags]).sum() == 6
