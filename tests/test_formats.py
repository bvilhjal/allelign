"""Formats and N rules beyond ldpred3's reader."""

import io
import math
import warnings

import numpy as np
import pytest

import allelign.sumstats as S
from allelign import (ColumnMappingError, detect_columns, inspect_columns,
                      n_eff_case_control, read_sumstats, write_sumstats)


def _write(tmp_path, text, name="ss.txt"):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


@pytest.fixture(params=[False, True], ids=["reference", "jit"])
def jit(request, monkeypatch):
    """Run each test through the reference loop and the Numba block parser."""
    if request.param:
        if S._jit_kernels() is None:
            pytest.skip("Numba JIT unavailable")
        monkeypatch.setattr(S, "_JIT_MIN_CHARS", 0)
    else:
        monkeypatch.setattr(S, "_jit_kernels", lambda: None)
    return request.param


def test_plink2_a1_is_resolved_against_ref_and_alt(tmp_path):
    path = _write(tmp_path,
                  "#CHROM\tPOS\tID\tREF\tALT\tA1\tA1_FREQ\tOBS_CT\tBETA\tSE\tP\n"
                  "1\t100\trs1\tA\tG\tG\t0.2\t1000\t0.1\t0.01\t1e-5\n"
                  "1\t200\trs2\tC\tT\tC\t0.7\t1000\t-0.2\t0.01\t1e-9\n")
    ss = read_sumstats(path)
    assert list(ss.ea) == ["G", "C"]
    assert list(ss.oa) == ["A", "T"]           # the non-tested allele per row
    np.testing.assert_allclose(ss.eaf, [0.2, 0.7])
    assert ss.parse_log["layout"]["plink2_alt"] == "ALT"


def test_plink2_omitted_column_is_the_other_allele(tmp_path, jit):
    path = _write(tmp_path,
                  "#CHROM\tPOS\tID\tREF\tALT\tA1\tOMITTED\tOBS_CT\tOR\tLOG(OR)_SE\tP\n"
                  "1\t100\trs1\tA\tG\tA\tG\t1000\t1.2\t0.05\t1e-5\n")
    ss = read_sumstats(path)
    assert list(ss.ea) == ["A"] and list(ss.oa) == ["G"]
    np.testing.assert_allclose(ss.beta, [math.log(1.2)])
    np.testing.assert_allclose(ss.se, [0.05])


def test_regression_test_rows_keep_additive_effects_before_qc(tmp_path, jit, monkeypatch):
    from allelign import qc_sumstats
    path = _write(tmp_path,
        "#CHROM\tPOS\tID\tREF\tALT\tA1\tOMITTED\tOBS_CT\tBETA\tSE\tP\tTEST\n"
        "1\t1e100\trs1\tA\tG\tG\tA\t1000\t0.9\tNA\t0.1\tAGE\n"
        "1\t100\trs1\tA\tG\tG\tA\t1000\t0.1\tNA\t0.1\t add \n"
        "1\t200\trs2\tC\tT\tT\tC\t1000\t-0.2\t0.01\t0.1\tADD-CONDTL\n"
        "1\t200\trs2\tC\tT\tT\tC\t1000\t2.0\t0.01\t0.1\tADD-INT_SNP\n"
        "1\t200\trs2\tC\tT\tT\tC\t1000\t3.0\t0.01\t0.1\tDOMDEV\n")
    if jit:
        # Do not let the reader's general replay hide a compiled-path defect.
        def unexpected_fallback(*args, **kwargs):
            raise AssertionError("rectangular ASCII input must use the JIT parser")
        monkeypatch.setattr(S, "_parse_rows_python", unexpected_fallback)
        monkeypatch.setattr(S, "_BLOCK_CHARS", 150)
    with pytest.warns(RuntimeWarning, match="ignored 3 of 5 rows"):
        ss = read_sumstats(path)
    assert ss.id.tolist() == ["rs1", "rs2"]
    np.testing.assert_array_equal(ss.beta, [0.1, -0.2])
    assert ss.se[0] == pytest.approx(0.1 / S._two_sided_z("0.1"))
    assert ss.parse_log["n_se_from_pval"] == 1
    assert ss.parse_log["n_input"] == 5 and ss.parse_log["n_kept"] == 2
    assert ss.parse_log["n_dropped_test"] == 3
    assert ss.parse_log["accepted_test_values"] == ["ADD", "ADD-CONDTL"]
    assert inspect_columns(path)["mapping"]["test"] == "TEST"
    assert qc_sumstats(ss)[0].tolist() == [True, True]


@pytest.mark.parametrize("test", ["DOM", "REC", "ADD-SKAT", "AGE", "", "unknown"])
def test_unsupported_regression_test_never_becomes_a_snp_effect(tmp_path, jit, test):
    path = _write(tmp_path, "SNP\tA1\tA2\tBETA\tSE\tN\tTEST\n"
                  f"rs1\tA\tG\t0.1\t0.01\t1000\t{test}\n")
    with pytest.warns(RuntimeWarning, match="ignored 1 of 1 rows"):
        ss = read_sumstats(path)
    assert len(ss) == 0
    assert ss.parse_log["n_input"] == ss.parse_log["n_dropped_test"] == 1
    assert ss.parse_log["n_kept"] == 0


def test_regression_test_filter_survives_jit_block_replay(tmp_path, jit, monkeypatch):
    # Unicode and a truncated row force the block's reference fallback.
    path = _write(tmp_path, "SNP\tA1\tA2\tBETA\tSE\tN\tTEST\n"
                  "rsé\tA\tG\t0.1\t0.01\t1000\tADD-CONDTL\n"
                  "rs2\tA\tG\t0.2\t0.01\t1000\n")
    monkeypatch.setattr(S, "_BLOCK_CHARS", 40)
    with pytest.warns(RuntimeWarning, match="ignored 1 of 2 rows"):
        ss = read_sumstats(path)
    assert ss.id.tolist() == ["rsé"]
    assert ss.parse_log["n_input"] == 2 and ss.parse_log["n_dropped_test"] == 1


def test_regenie_genpos_and_log10p(tmp_path, jit):
    path = _write(tmp_path,
                  "CHROM GENPOS ID ALLELE0 ALLELE1 A1FREQ INFO N TEST BETA SE CHISQ LOG10P\n"
                  "1 1000 rs1 A G 0.3 0.9 5000 ADD 0.05 NA 9 5\n"
                  "2 2000 rs2 C T 0.4 0.95 5000 ADD -0.02 0.004 25 6.2\n")
    ss = read_sumstats(path)
    assert list(ss.pos) == [1000, 2000]
    assert list(ss.ea) == ["G", "T"] and list(ss.oa) == ["A", "C"]
    z = S._z_from_log10p("5")
    assert ss.se[0] == pytest.approx(0.05 / z)
    assert ss.se[1] == 0.004
    assert ss.parse_log["n_se_from_pval"] == 1


def test_bolt_keeps_bp_over_genetic_genpos(tmp_path):
    path = _write(tmp_path,
                  "SNP CHR BP GENPOS ALLELE1 ALLELE0 A1FREQ BETA SE P_BOLT_LMM\n"
                  "rs1 1 12345 0.01 A G 0.3 0.1 0.01 1e-8\n")
    assert list(read_sumstats(path, n_eff=1000).pos) == [12345]


def test_huge_log10p_uses_the_tail_solver():
    assert S._z_from_log10p("500") == pytest.approx(S._two_sided_z("1e-500"),
                                                    rel=1e-12)
    assert S._z_from_log10p("0") != S._z_from_log10p("0")      # NaN
    assert S._z_from_log10p("NA") != S._z_from_log10p("NA")


def test_gwas_catalog_harmonised_uses_the_hm_set(tmp_path, jit):
    # Submitted columns on another build with the effect allele swapped.
    path = _write(tmp_path,
                  "chromosome\tbase_pair_location\teffect_allele\tother_allele\t"
                  "beta\tstandard_error\tp_value\tn\thm_rsid\thm_chrom\thm_pos\t"
                  "hm_effect_allele\thm_other_allele\thm_beta\t"
                  "hm_effect_allele_frequency\n"
                  "1\t752721\tG\tA\t0.1\t0.01\t1e-5\t900\trs3131972\t1\t817341\t"
                  "A\tG\t-0.1\t0.2\n")
    ss = read_sumstats(path)
    assert list(ss.id) == ["rs3131972"] and list(ss.pos) == [817341]
    assert list(ss.ea) == ["A"] and list(ss.oa) == ["G"]
    np.testing.assert_allclose(ss.beta, [-0.1])
    np.testing.assert_allclose(ss.eaf, [0.2])
    assert ss.parse_log["layout"]["gwas_catalog_harmonised"] is True
    # Without the harmonised frequency the submitted one may count the
    # submitted (here swapped) effect allele: it is dropped, not misread.
    no_hm_eaf = _write(tmp_path,
                       "chromosome\tbase_pair_location\teffect_allele\tother_allele\t"
                       "effect_allele_frequency\tbeta\tstandard_error\tn\thm_rsid\t"
                       "hm_pos\thm_effect_allele\thm_other_allele\thm_beta\n"
                       "1\t752721\tG\tA\t0.8\t0.1\t0.01\t900\trs3131972\t817341\t"
                       "A\tG\t-0.1\n", name="no_hm_eaf.tsv")
    ss = read_sumstats(no_hm_eaf)
    assert list(ss.ea) == ["A"] and list(ss.oa) == ["G"] and np.isnan(ss.eaf[0])
    np.testing.assert_allclose(ss.beta, [-0.1])
    assert "eaf_dropped" in ss.parse_log["layout"]


def test_harmonised_alleles_without_harmonised_effect_use_the_submitted_set(tmp_path):
    # The submitted beta counts the submitted effect allele; pairing it with
    # the (possibly swapped) hm_ alleles would flip signs.
    path = _write(tmp_path,
                  "rsid\tchromosome\tbase_pair_location\teffect_allele\t"
                  "other_allele\tbeta\tse\tn\thm_rsid\thm_chrom\thm_pos\t"
                  "hm_effect_allele\thm_other_allele\n"
                  "rs1\t1\t752721\tG\tA\t0.1\t0.01\t900\trs1\t1\t817341\tA\tG\n")
    ss = read_sumstats(path)
    assert list(ss.ea) == ["G"] and list(ss.pos) == [752721]
    assert ss.beta[0] == 0.1
    assert "gwas_catalog_harmonised_ignored" in ss.parse_log["layout"]
    only_hm = _write(tmp_path, "hm_rsid\thm_effect_allele\thm_other_allele\t"
                     "beta\tse\tn\nrs1\tA\tG\t0.1\t0.01\t900\n", name="b.txt")
    with pytest.raises(ValueError, match="allele column"):
        read_sumstats(only_hm)
    with pytest.raises(ColumnMappingError, match="nope"):
        read_sumstats(only_hm, ea="nope")


def test_daner_control_frequency_and_neff(tmp_path, jit):
    path = _write(tmp_path,
                  "CHR SNP BP A1 A2 FRQ_A_3000 FRQ_U_5000 INFO OR SE P Nca Nco Neff\n"
                  "1 rs1 100 A G 0.31 0.30 0.95 1.1 0.02 0.01 3000 5000 7400\n")
    ss = read_sumstats(path)
    np.testing.assert_allclose(ss.eaf, [0.30])
    np.testing.assert_allclose(ss.n_eff, [7400])          # explicit Neff wins
    assert ss.parse_log["n_eff_source"] == "column:neff"
    assert ss.parse_log["layout"]["eaf_from"] == "FRQ_U_5000"


def test_harmonised_odds_ratio_fills_missing_beta_without_mixing_alleles(tmp_path, jit):
    path = _write(tmp_path,
                  "hm_effect_allele hm_other_allele hm_beta hm_odds_ratio "
                  "effect_allele other_allele beta odds_ratio se n\n"
                  "A G NA 0.8 G A 3 1.25 0.01 1000\n"
                  "A G 0.2 8 G A 3 1.25 0.01 1000\n"
                  "A G NA NA G A 3 1.25 0.01 1000\n")
    ss = read_sumstats(path)
    np.testing.assert_equal(ss.beta, [math.log(0.8), 0.2, np.nan])
    assert ss.ea.tolist() == ["A"] * 3
    np.testing.assert_equal(read_sumstats(path, beta="hm_beta").beta,
                            [np.nan, 0.2, np.nan])
    np.testing.assert_equal(read_sumstats(path, **{"or": "hm_odds_ratio"}).beta,
                            [math.log(0.8), math.log(8), np.nan])


def test_plain_odds_ratio_fallback_and_inspect(tmp_path, jit):
    path = _write(tmp_path, "A1 A2 BETA OR N P\nA C NA 1.3 1000 1e-3\n")
    check = inspect_columns(path)
    assert check["effect_sample"] == {
        "n_rows": 1, "columns_without_usable_values": ["BETA"]}
    assert not check["missing"]
    ss = read_sumstats(path)
    assert ss.beta.tolist() == [math.log(1.3)]
    assert ss.se[0] > 0


def test_fastgwa_frequency_and_neale_numeric_sex_chromosome(tmp_path, jit):
    fastgwa = _write(tmp_path, "CHR SNP POS A1 A2 N AF1 BETA SE P\n"
                     "1 rs1 10 A C 2000 0.27 0.1 0.01 1e-4\n")
    assert read_sumstats(fastgwa).eaf.tolist() == [0.27]
    neale = _write(tmp_path, "variant beta se n\nchr01:10:C:A 1 1 2000\n"
                  "23:200:C:T 1 1 2000\n", name="neale.tsv")
    ss = read_sumstats(neale)
    assert ss.chrom.tolist() == ["1", "X"]
    assert ss.pos.tolist() == [10, 200]


def test_case_control_columns_give_effective_n(tmp_path, jit):
    path = _write(tmp_path,
                  "SNP\tA1\tA2\tBETA\tSE\tN\tN_CASES\tN_CONTROLS\n"
                  "rs1\tA\tG\t0.1\t0.01\t11000\t1000\t10000\n"
                  "rs2\tA\tG\t0.1\t0.01\t11000\tNA\t10000\n")
    with pytest.warns(RuntimeWarning, match="case and control"):
        ss = read_sumstats(path)
    assert ss.n_eff[0] == pytest.approx(4 / (1 / 1000 + 1 / 10000))
    assert np.isnan(ss.n_eff[1])
    assert ss.parse_log["n_eff_source"] == "case_control"
    # An explicit N column override keeps the total.
    assert read_sumstats(path, n_eff="N").n_eff[0] == 11000


@pytest.mark.parametrize("total,effective", [
    ("N", "Effective_N"), ("OBS_CT", "N_effective"),
    ("sample_size", "all_inv_var_meta_effective")])
def test_effective_n_column_wins_over_total_n(tmp_path, jit, total, effective):
    # Total-N aliases precede these effective-N names in COLUMN_ALIASES; a
    # 10%-case GWAS read at its total N would be fitted at ~2.8x its N_eff.
    path = _write(tmp_path, f"SNP\tA1\tA2\tBETA\tSE\t{total}\t{effective}\n"
                  "rs1\tA\tG\t0.1\t0.01\t100000\t36000\n"
                  "rs2\tC\tT\t-0.1\t0.01\t99000\t35640\n")
    ss = read_sumstats(path)
    # COVID-HGI's column is a quarter of the balanced scale (see below).
    scale = 4 if effective == "all_inv_var_meta_effective" else 1
    np.testing.assert_array_equal(ss.n_eff, [36000 * scale, 35640 * scale])
    assert ss.parse_log["n_eff_source"] == f"column:{effective.lower()}"
    assert ss.parse_log["columns"]["n_eff"] == effective
    assert detect_columns(path)[1]["n_eff"] == effective
    assert inspect_columns(path)["n_source"] == f"column:{effective.lower()}"
    # An explicit override still reads the total.
    forced = read_sumstats(path, n_eff=total)
    np.testing.assert_array_equal(forced.n_eff, [100000, 99000])
    assert forced.parse_log["n_eff_source"] == f"column:{total.lower()}"
    # A lone total-N column is read as before.
    only = _write(tmp_path, f"SNP\tA1\tA2\tBETA\tSE\t{total}\n"
                  "rs1\tA\tG\t0.1\t0.01\t100000\n"
                  "rs2\tC\tT\t-0.1\t0.01\t99000\n", name="only.txt")
    alone = read_sumstats(only)
    np.testing.assert_array_equal(alone.n_eff, [100000, 99000])
    assert alone.parse_log["n_eff_source"] == f"column:{total.lower()}"


def test_covidhgi_effective_n_is_put_on_the_balanced_scale(tmp_path, jit):
    # R7 stores floor(sum_i a_i b_i / (a_i + b_i)) over cohorts; the balanced
    # case-control N_eff of the same cohorts is four times that.
    cohorts = [(1200, 30000), (450, 9000), (3000, 52000)]
    stored = int(sum(a * b / (a + b) for a, b in cohorts))
    path = _write(tmp_path, "SNP\trsid\t#CHR\tPOS\tREF\tALT\t"
                  "all_inv_var_meta_beta\tall_inv_var_meta_sebeta\t"
                  "all_inv_var_meta_effective\n"
                  f"1:100:A:G\trs1\t1\t100\tA\tG\t0.1\t0.02\t{stored}\n")
    ss = read_sumstats(path)
    assert ss.n_eff[0] == 4 * stored
    assert ss.n_eff[0] == pytest.approx(
        sum(n_eff_case_control(a, b) for a, b in cohorts), abs=4)
    assert ss.parse_log["n_eff_scale"]["factor"] == 4
    assert inspect_columns(path)["n_scale"] == 4
    # A caller's scalar N is never rescaled.
    assert read_sumstats(path, n_eff=5000).n_eff[0] == 5000


@pytest.mark.parametrize("header,values,name", [
    ("Neff\tN_CASES\tN_CONTROLS", "3600\t1000\t10000", "Neff"),
    ("N\tN_CASES\tN_CONTROLS\tEffective_N", "11000\t1000\t10000\t3600",
     "Effective_N")], ids=["Neff", "N+Effective_N"])
def test_effective_n_column_wins_over_case_control_counts(tmp_path, jit, header,
                                                          values, name):
    path = _write(tmp_path, f"SNP\tA1\tA2\tBETA\tSE\t{header}\n"
                  f"rs1\tA\tG\t0.1\t0.01\t{values}\n")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ss = read_sumstats(path)
    assert not any("case and control" in str(w.message) for w in caught)
    assert ss.n_eff[0] == 3600
    assert ss.parse_log["n_eff_source"] == f"column:{name.lower()}"


def test_scalar_case_control_counts(tmp_path):
    path = _write(tmp_path, "SNP\tA1\tA2\tBETA\tSE\nrs1\tA\tG\t0.1\t0.01\n")
    ss = read_sumstats(path, n_cases=2000, n_controls=8000)
    assert ss.n_eff[0] == pytest.approx(n_eff_case_control(2000, 8000))
    with pytest.raises(ValueError, match="given together"):
        read_sumstats(path, n_cases=2000)
    with pytest.raises(ValueError, match="no sample-size"):
        read_sumstats(path)
    assert np.isnan(read_sumstats(path, require_n=False).n_eff[0])


def test_n_eff_case_control_balanced_imbalanced_arrays_and_rejection():
    # Moved from ldpred3/tests/test_scale.py; ldpred3.scale re-exports this.
    # balanced case/control -> effective N == total N
    assert n_eff_case_control(5000, 5000) == pytest.approx(10000)
    # extreme imbalance -> approaches 4 * n_case
    assert n_eff_case_control(1000, 10**9) == pytest.approx(4000, rel=1e-3)
    # arrays
    n = n_eff_case_control(np.array([5000, 1000]), np.array([5000, 9000]))
    assert np.allclose(n, [10000, 4 / (1 / 1000 + 1 / 9000)])
    with pytest.raises(ValueError, match="positive"):
        n_eff_case_control(0, 100)


def test_neale_variant_strings(tmp_path):
    path = _write(tmp_path,
                  "variant\tminor_allele\tminor_AF\tlow_confidence_variant\t"
                  "n_complete_samples\tAC\tytx\tbeta\tse\ttstat\tpval\n"
                  "1:15791:C:T\tT\t0.01\ttrue\t361194\t5\t3\t0.02\t0.01\t2\t0.04\n"
                  "X:2700157:G:A\tA\t0.2\tfalse\t361194\t5\t3\t-0.01\t0.003\t-3\t0.001\n")
    ss = read_sumstats(path)
    assert list(ss.chrom) == ["1", "X"] and list(ss.pos) == [15791, 2700157]
    assert list(ss.ea) == ["T", "A"] and list(ss.oa) == ["C", "G"]
    assert np.isnan(ss.eaf).all()              # minor_AF is not an EAF
    np.testing.assert_allclose(ss.n_eff, [361194, 361194])


def test_finngen_layout(tmp_path, jit):
    path = _write(tmp_path,
                  "#chrom\tpos\tref\talt\trsids\tnearest_genes\tpval\tmlogp\tbeta\t"
                  "sebeta\taf_alt\taf_alt_cases\taf_alt_controls\n"
                  "1\t13668\tG\tA\trs2691328\tOR4F5\t0.5\t0.3\t0.01\t0.02\t0.006\t"
                  "0.006\t0.006\n")
    ss = read_sumstats(path, n_cases=10000, n_controls=300000)
    assert list(ss.ea) == ["A"] and list(ss.oa) == ["G"]
    assert list(ss.id) == ["rs2691328"]
    np.testing.assert_allclose(ss.eaf, [0.006])


def test_write_sumstats_round_trips_bit_for_bit(tmp_path):
    path = _write(tmp_path,
                  "SNP\tCHR\tBP\tA1\tA2\tBETA\tSE\tN\tEAF\tINFO\n"
                  "rs1\t1\t100\ta\tg\t0.1234567890123456\t0.01\t1000\tNA\t0.9\n"
                  "\t2\t200\tC\tT\t-3e-300\t1e-5\t5e4\t0.25\tNA\n")
    ss = read_sumstats(path)
    out = tmp_path / "out.tsv.gz"
    write_sumstats(out, ss)
    back = read_sumstats(out)
    for f in ("pos", "ea", "oa", "chrom"):
        assert list(getattr(back, f)) == list(getattr(ss, f)), f
    assert list(back.id) == ["rs1", "."]
    for f in ("beta", "se", "n_eff", "eaf", "info"):
        np.testing.assert_array_equal(getattr(back, f).view(np.int64),
                                      getattr(ss, f).view(np.int64), err_msg=f)


def test_inspect_columns_reports_layout_and_gaps(tmp_path):
    path = _write(tmp_path, "SNP\tA1\tBETA\tN\nrs1\tA\t0.1\t9\n")
    info = inspect_columns(path)
    assert set(info["missing"]) == {"oa", "se/pval"}
    assert info["n_source"] == "column:n"


def test_inspect_columns_reports_missing_n(tmp_path):
    path = _write(tmp_path, "SNP A1 A2 BETA SE\nrs1 A G 0.1 0.01\n")
    assert inspect_columns(path)["missing"] == ["n_eff"]
    with pytest.raises(ValueError, match="no sample-size column"):
        read_sumstats(path)


@pytest.mark.parametrize("options,expected", [
    ({"n_eff": 1000}, 1000),
    ({"n_cases": 2000, "n_controls": 8000}, 6400),
    ({"n_eff": "N"}, 10000),
    ({"n_eff": "5"}, 10000),
    ({"n_eff": 1000, "n_cases": "CasesCustom"}, 1000),
])
def test_inspect_and_read_share_n_arguments(tmp_path, options, expected):
    path = _write(tmp_path, "SNP A1 A2 BETA SE N CasesCustom\n"
                  "rs1 A G 0.1 0.01 10000 2000\n")
    info = inspect_columns(path, **options)
    ss = read_sumstats(path, **options)
    assert info["missing"] == []
    assert info["n_source"] == ss.parse_log["n_eff_source"]
    assert ss.n_eff[0] == expected


@pytest.mark.parametrize("options,match", [
    ({"n_cases": 2000}, "given together"),
    ({"n_cases": 2000, "n_controls": "N"}, "given together"),
    ({"n_eff": 1000, "n_cases": 2000, "n_controls": 8000}, "not both"),
    ({"n_eff": 0}, "finite positive"),
    ({"n_eff": np.nan}, "finite positive"),
    ({"n_eff": True}, "finite positive"),
])
def test_inspect_and_read_reject_invalid_n_arguments(tmp_path, options, match):
    path = _write(tmp_path, "SNP A1 A2 BETA SE N\nrs1 A G 0.1 0.01 10000\n")
    for read in (inspect_columns, read_sumstats):
        with pytest.raises(ValueError, match=match):
            read(path, **options)


@pytest.mark.parametrize("delim", ["\t", ","])
@pytest.mark.parametrize("block_fallback", [False, True])
def test_crlf_header_and_reference_parser(delim, block_fallback):
    # Raw CRLF can reach these helpers directly; disk reads normalise it first.
    text = delim.join(["A1", "A2", "BETA", "SE", "N", "SNP"]) + "\r\n"
    text += delim.join(["A", "G", "0.1", "0.01", "1000", "rs1"]) + "\r\n"
    fh = io.StringIO(text)
    detected, header = S._read_header(fh)
    assert detected == delim and header[-1] == "SNP"
    colmap, layout = S._build_colmap(header, {})
    plan = {"source": "column", "forced": None, "i_n": colmap["n_eff"],
            "i_nca": None, "i_nco": None}
    if block_fallback:
        # The short block falls back before any kernel is called.
        ss = S._parse_rows_jit(fh, delim, colmap, plan, (None, None, None))
    else:
        ss = S._parse_rows_python(fh, delim, colmap, layout, plan)
    assert ss.id.tolist() == ["rs1"]
    assert ss.n_eff.tolist() == [1000]


def test_or_beta_warning_still_fires(tmp_path):
    rows = "".join(f"rs{i}\tA\tG\t{1 + 0.01 * i}\t0.01\t100\n" for i in range(30))
    path = _write(tmp_path, "SNP\tA1\tA2\tBETA\tSE\tN\n" + rows)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ss = read_sumstats(path)
    assert ss.parse_log.get("suspected_odds_ratio_in_beta") is True
    assert any("odds ratios" in str(w.message) for w in caught)


@pytest.mark.parametrize('column', ['N', 'Neff'])
def test_explicit_count_columns_override_detected_n(tmp_path, jit, column):
    path = _write(tmp_path, f'SNP\tA1\tA2\tBETA\tSE\t{column}\tCasesCustom\tN_CONTROLS\n'
                  'rs1\tA\tG\t0.1\t0.01\t10000\t1000\t9000\n')
    with pytest.warns(RuntimeWarning, match='case and control'):
        ss = read_sumstats(path, n_cases='CasesCustom')
    assert ss.n_eff[0] == pytest.approx(3600)
    assert ss.parse_log['n_eff_source'] == 'case_control'
    assert inspect_columns(path, n_cases='CasesCustom')['n_source'] == 'case_control'
    # Explicit effective N still takes precedence over count mappings.
    assert read_sumstats(path, n_cases='CasesCustom', n_eff=column).n_eff[0] == 10000
    assert read_sumstats(path, n_cases='CasesCustom', n_eff=8000).n_eff[0] == 8000


def test_explicit_count_column_requires_its_partner(tmp_path):
    path = _write(tmp_path, 'SNP\tA1\tA2\tBETA\tSE\tNeff\tCasesCustom\n'
                  'rs1\tA\tG\t0.1\t0.01\t10000\t1000\n')
    for read in (read_sumstats, inspect_columns):
        with pytest.raises(ValueError, match='require both counts'):
            read(path, n_cases='CasesCustom')


def test_metal_markername_supplies_coordinates(tmp_path, jit):
    # Evangelou-style METAL output (e.g. GCST006630 as submitted): no
    # chrom/pos columns; MarkerName packs CHR:POS:TYPE on build 37.
    path = _write(tmp_path,
                  "MarkerName Allele1 Allele2 Freq1 Effect StdErr P "
                  "TotalSampleSize N_effective\n"
                  "10:100000625:SNP a g 0.5663 -0.0432 0.0174 0.01294 "
                  "757601 756275\n"
                  "X:12345:SNP c t 0.2 0.01 0.02 0.5 757601 700000\n"
                  "rs999 a t 0.5 0.03 0.03 0.4 757601 1000\n")
    ss = read_sumstats(path)
    assert list(np.asarray(ss.chrom, dtype=object)) == ["10", "X", ""]
    assert list(np.asarray(ss.pos)) == [100000625, 12345, 0]
    assert ss.parse_log["coords_from_id"] == 2
    assert list(np.asarray(ss.id, dtype=object))[0] == "10:100000625:SNP"
    assert list(np.asarray(ss.ea, dtype=object))[:1] == ["A"]


def test_partial_harmonised_header_never_mixes_allele_sets(tmp_path, jit):
    # Submitted A/G with a harmonised effect allele and hm_beta but no
    # hm_other_allele: no complete directional set, so nothing is guessed.
    path = _write(tmp_path, "variant_id\tchromosome\tbase_pair_location\t"
                  "other_allele\thm_effect_allele\thm_beta\tstandard_error\tn\n"
                  "rs1\t1\t100\tA\tG\t0.2\t0.01\t1000\n")
    with pytest.raises(ValueError, match="hm_other_allele are ignored"):
        read_sumstats(path)
    info = inspect_columns(path)
    assert "gwas_catalog_partial_harmonised" in info["layout"]
    # An explicit mapping still wins.
    ss = read_sumstats(path, ea="hm_effect_allele", beta="hm_beta")
    assert ss.ea[0] == "G" and ss.oa[0] == "A" and ss.beta[0] == 0.2


def test_unusable_p_falls_back_to_log10p(tmp_path, jit):
    path = _write(tmp_path, "SNP\tA1\tA2\tBETA\tP\tLOG10P\tN\n"
                  "rs1\tA\tG\t0.1\t0\t500\t1000\n"
                  "rs2\tA\tG\t0.1\tNA\t2\t1000\n"
                  "rs3\tA\tG\t0.1\t0.01\t9\t1000\n")
    ss = read_sumstats(path)
    from allelign.sumstats import _z_from_log10p, _two_sided_z
    assert ss.se[0] == pytest.approx(0.1 / _z_from_log10p("500"))
    assert ss.se[1] == pytest.approx(0.1 / _z_from_log10p("2"))
    assert ss.se[2] == pytest.approx(0.1 / _two_sided_z("0.01"))
    assert ss.parse_log["n_se_from_pval"] == 3


def test_packed_coordinates_are_found_after_the_first_hundred_ids(tmp_path, jit):
    rows = "".join(f"rs{i}\tA\tG\t0.1\t0.01\t1000\n" for i in range(100))
    path = _write(tmp_path, "SNP\tA1\tA2\tBETA\tSE\tN\n" + rows
                  + "1:101\tA\tG\t0.1\t0.01\t1000\n")
    ss = read_sumstats(path)
    assert ss.pos[100] == 101 and ss.chrom[100] == "1"
    assert ss.parse_log["coords_from_id"] == 1
