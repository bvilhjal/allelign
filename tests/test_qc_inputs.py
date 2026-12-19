"""Small file-level QC regressions."""
import numpy as np
import pytest

from allelign import read_sumstats, qc_sumstats, impute_n_eff


@pytest.mark.parametrize("total", [0, -1, np.nan, np.inf, True])
def test_bad_total_is_not_an_anchor(total):
    with pytest.raises(ValueError, match="n_total"):
        impute_n_eff([.1], [.2], total)


def test_swapped_duplicate_and_overflow(tmp_path):
    path = tmp_path / "gwas.tsv"
    path.write_text("ID CHR POS EA OA BETA SE N\n"
                    ". 1 11 A G 1 1 100\n"
                    ". 1 11 G A -1 1 100\n"
                    ". 1 11 A C 1 1 100\n"
                    "huge 1 12 A T 1e250 1 100\n")
    with np.errstate(over="raise"):
        keep, log = qc_sumstats(read_sumstats(path), max_chisq=100)
    assert keep.tolist() == [False, False, True, False]
    assert log["n_drop_duplicate"] == 2
    assert log["n_drop_chisq_outlier"] == 1


def test_extreme_max_anchor_warns(tmp_path):
    path = tmp_path / "gwas.tsv"
    path.write_text("ID EA OA BETA SE N\na A G 1 1 100\nb A G 1 1 100\nc A G 1 1 900\n")
    with pytest.warns(UserWarning, match="median"):
        keep, _ = qc_sumstats(read_sumstats(path), min_n_anchor="max")
    assert keep.tolist() == [False, False, True]
