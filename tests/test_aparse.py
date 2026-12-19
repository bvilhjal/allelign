"""Regression cases for reading and inspecting the same summary statistics."""

import gzip
import math

import numpy as np
import pytest

import allelign.sumstats as S
from allelign.cli import main


def _file(tmp_path, text):
    path = tmp_path / "study.txt"
    path.write_text(text)
    return path


def test_catalog_directional_overrides(tmp_path):
    path = _file(tmp_path, "EA OA BETA OR EAF hm_effect_allele hm_other_allele "
                 "hm_beta hm_odds_ratio hm_effect_allele_frequency SE N\n"
                 "C T -.06 .94 .8 T C .06 1.064 .2 .05 500\n")
    for args in ({"beta": "BETA"}, {"or": 3}, {"ea": "EA"}, {"oa": 1},
                 {"eaf": "EAF"}, {"beta": 7, "or": "OR"}):
        for read in (S.detect_columns, S.inspect_columns, S.read_sumstats):
            with pytest.raises(S.ColumnMappingError, match="hm_") as err:
                read(path, **args)
            assert "study.txt" in str(err.value)
    assert S.read_sumstats(path, beta="hm_beta").beta[0] == .06
    ss = S.read_sumstats(path, ea="EA", oa="OA", beta="BETA", eaf="EAF")
    assert (ss.ea[0], ss.oa[0], ss.beta[0], ss.eaf[0]) == ("C", "T", -.06, .8)


def test_partial_catalog_ignores_harmonised_se(tmp_path):
    for other in ("", " hm_other_allele"):
        path = _file(tmp_path, f"A1 A2 BETA N hm_standard_error hm_effect_allele{other}\n"
                     "A G .2 500 .05 G A\n")
        assert "se/pval" in S.inspect_columns(path)["missing"]
        assert np.isnan(S.read_sumstats(path).se[0])
        assert S.read_sumstats(path, se="hm_standard_error").se[0] == .05


def test_plink_tested_allele_override(tmp_path):
    for name in ("A1", "TESTED"):
        path = _file(tmp_path, f"#CHROM POS ID REF ALT {name} BETA SE OBS_CT\n"
                     "1 100 rs1 A G G .1 .01 1000\n1 200 rs2 C T C -.2 .01 1000\n")
        for ea in (name, 5):
            ss = S.read_sumstats(path, ea=ea)
            assert ss.oa.tolist() == ["A", "T"]
            assert ss.parse_log["layout"]["plink2_alt"] == "ALT"
        assert S.read_sumstats(path, ea=name, oa="REF").oa.tolist() == ["A", "C"]


def test_hgi_renamed_effect_preserves_rsid_and_name_based_scale(tmp_path):
    path = _file(tmp_path, "#CHR POS REF ALT SNP rsid renamed all_inv_var_meta_sebeta "
                 "all_inv_var_meta_effective\n1 100 A C 1:200:A:C rs1 .2 .05 130\n")
    ss = S.read_sumstats(path, beta="renamed")
    assert (ss.id[0], ss.pos[0], ss.n_eff[0]) == ("rs1", 100, 520)
    assert S.inspect_columns(path, beta="renamed")["n_scale"] == 4
    assert S.read_sumstats(path, beta="renamed", id="SNP").id[0] == "1:200:A:C"
    path = _file(tmp_path, "A1 A2 BETA SE all_inv_var_meta_effective\nA G .2 .05 130\n")
    ss = S.read_sumstats(path, n_eff="all_inv_var_meta_effective")
    assert ss.n_eff[0] == 520 and ss.parse_log["n_eff_scale"]["factor"] == 4


@pytest.mark.parametrize("first", ["SNP", '"note,with\ttab"'])
def test_quoted_data_and_delimiter(tmp_path, first):
    path = _file(tmp_path, f'{first},A1,A2,BETA,SE,N\n"rs,1",A,G,".2",.05,500\n')
    info = S.inspect_columns(path)
    assert info["delimiter"] == "," and "effect_sample" not in info
    assert S.read_sumstats(path).beta[0] == .2


def test_duplicate_selected_header_needs_index(tmp_path):
    path = _file(tmp_path, "EA OA BETA beta SE N note note\nA G .2 -.2 .01 500 x y\n")
    for kwargs in ({}, {"beta": "BETA"}):
        with pytest.raises(S.ColumnMappingError, match="duplicate.*BETA"):
            S.detect_columns(path, **kwargs)
    ss = S.read_sumstats(path, beta=3)
    assert ss.beta[0] == -.2
    assert ss.parse_log["column_indices"] == S.inspect_columns(path, beta="3")["column_indices"] == {"beta": 3}


def test_exact_positions(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "_JIT_MIN_CHARS", 0)
    tokens = ["10001.0000000000001", "9007199254740993", "9223372036854775807",
              "9223372036854775808", "999999999999999e4", "1.20e2", "-3",
              "1e999999", "NA", "9223372036854775807.0", "1.000000000000001e1"]
    expected = [0, 2**53 + 1, 2**63 - 1, 0, 0, 120, 0, 0, 0, 2**63 - 1, 0]
    for header, fmt in (("CHR BP A1 A2", "1 {} A G"), ("variant", "1:{}:G:A")):
        path = _file(tmp_path, f"{header} BETA SE N\n" +
                     "".join(fmt.format(x) + " .2 .01 500\n" for x in tokens))
        assert S.read_sumstats(path).pos.tolist() == expected


def test_packed_coordinates(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "_JIT_MIN_CHARS", 0)
    ids = ["rs1", "10:1:SNP", "chr010:2", "X:03", "10:4", "1:1e2",
           "1:9223372036854775807", "1:9223372036854775808", "1:²", "0:5"]
    path = _file(tmp_path, "SNP A1 A2 BETA SE N\n" +
                 "".join(f"{i} A G .2 .05 500\n" for i in ids))
    ss = S.read_sumstats(path)
    assert ss.pos.tolist() == [0, 1, 2, 3, 4, 0, 2**63 - 1, 0, 0, 0]
    assert ss.chrom.tolist() == ["", "10", "10", "X", "10", "", "1", "", "", ""]
    assert ss.chrom[1] is ss.chrom[2] is ss.chrom[4]
    assert ss.parse_log["coords_from_id"] == 5
    path = _file(tmp_path, "SNP BP A1 A2 BETA SE N\n1:9223372036854775808 10 A G .2 .05 500\n")
    ss = S.read_sumstats(path)
    assert (ss.chrom[0], ss.pos[0]) == ("1", 10)


def test_se_from_extreme_probabilities(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "_JIT_MIN_CHARS", 0)
    path = _file(tmp_path, "A1 A2 BETA P LOG10P N\nA G .2 9e-324 NA 200\n"
                 "A G .2 NA 1e-20 200\nA G .2 NA 1e-16 200\n"
                 "A G .2 .99999999999999999999 NA 200\n")
    ss = S.read_sumstats(path)
    # The central normal mass is sqrt(2/pi) z + O(z^3) near zero.
    small = math.sqrt(math.pi / 2)
    assert ss.se[0] == pytest.approx(.005198878891351882, rel=1e-12, abs=0)
    np.testing.assert_allclose(ss.se[1:], .2 / (small * np.array(
        [math.log(10) * 1e-20, math.log(10) * 1e-16, 1e-20])), rtol=2e-14)
    assert ss.parse_log["n_se_from_pval"] == 4


@pytest.mark.parametrize("bad", ['"rs1,A,G,.2,.05,500', 'rs1,A,G,.2,.05,5\0'])
def test_bad_row_has_path_and_line(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(S, "_BLOCK_CHARS", 18)
    monkeypatch.setattr(S, "_JIT_MIN_CHARS", 0)
    path = _file(tmp_path, f"SNP,A1,A2,BETA,SE,N\nrs0,A,G,NA,.05,500\n\n{bad}\n")
    for read in (S.inspect_columns, S.read_sumstats):
        with pytest.raises(ValueError, match=r"study.txt.*line 4"):
            read(path)


def test_bad_header_has_path_and_line(tmp_path):
    path = _file(tmp_path, '"SNP,A1,A2,BETA,SE,N\n')
    with pytest.raises(ValueError, match=r"study.txt.*line 1"):
        S.detect_columns(path)


def test_corrupt_gzip_has_path_at_cli(tmp_path, capsys):
    path = tmp_path / "study.gz"
    data = gzip.compress(b"EA OA BETA SE N\nA G .2 .05 500\n")
    for blob in (data[:-3], data + gzip.compress(b"\xff\n")):
        path.write_bytes(blob)
        assert main(["clean", str(path), "-o", str(tmp_path / "out")]) == 2
        assert "study.gz" in capsys.readouterr().err


def test_pgs_banner_explains_score_reader(tmp_path):
    path = _file(tmp_path, "###PGS CATALOG SCORING FILE\n#format_version=2.0\nrsID\teffect_weight\n")
    for read in (S.inspect_columns, S.read_sumstats):
        with pytest.raises(ValueError, match="read_scoring_file"):
            read(path)


def test_nonfinite_counts_fail_for_either_group():
    for bad in (np.nan, np.inf, [50, np.inf]):
        for args in ((bad, 100), (100, bad)):
            with pytest.raises(ValueError, match="finite"):
                S.n_eff_case_control(*args)
