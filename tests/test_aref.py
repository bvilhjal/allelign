"""Reference parsing, alignment and build regressions from the December review."""

from contextlib import contextmanager
from http.client import IncompleteRead
import io

import numpy as np
import pytest

from allelign import lift, status
from allelign.align import (count_positional_only_matches, coverage_message,
                            diagnose_match, harmonize, reference_coverage,
                            variant_indices)
from allelign.sumstats import Sumstats
from allelign.variants import Variants, read_bim, read_pvar


def _reference(ids, pos, *, alternate_id=None, a1="A", a2="C"):
    n = len(ids)
    return Variants(np.full(n, "1"), np.asarray(ids), np.asarray(pos),
                    np.broadcast_to(a1, (n,)), np.broadcast_to(a2, (n,)),
                    alternate_id=alternate_id).freeze()


def _stats(ids, pos, *, chrom="1", ea="A", oa="C"):
    n = len(ids)
    return Sumstats(np.asarray(ids), np.broadcast_to(chrom, (n,)),
                    np.asarray(pos), np.broadcast_to(ea, (n,)),
                    np.broadcast_to(oa, (n,)), np.full(n, 0.25),
                    np.full(n, 0.05), np.full(n, 1_000.0),
                    np.full(n, 0.3), np.ones(n))


@pytest.fixture
def shift_chains(tmp_path, monkeypatch):
    chains = {}
    for pair, start, target in [(("GRCh37", "GRCh38"), 0, 50),
                               (("GRCh38", "GRCh37"), 50, 0)]:
        path = tmp_path / f"{pair[0]}.chain"
        path.write_text(f"chain 1 chr1 2000000 + {start} {start + 1000000} "
                        f"chr1 2000000 + {target} {target + 1000000} 1\n1000000\n")
        chains[pair] = lift.read_chain(path)
    monkeypatch.setattr(lift, "load_chain", lambda s, t, **_: chains[s, t])


@pytest.mark.parametrize("n_matches", [2, 20])
def test_auto_build_rejects_little_positional_evidence(shift_chains, n_matches):
    pos = np.arange(1, 10_001) * 90
    ss = _stats(np.full(pos.size, ""), pos)
    ref = _reference([f"other{k}" for k in range(n_matches)], pos[:n_matches] - 50)
    if n_matches >= 20:
        with pytest.warns(RuntimeWarning, match="which matched 20 variants"):
            result = harmonize(ss, ref)
    else:
        result = harmonize(ss, ref)
    record = result.log["liftover"]
    assert len(result) == (n_matches if n_matches >= 20 else 0)
    assert record["applied"] is (n_matches >= 20)
    detected = record["detected"]
    assert detected["n_matched"]["GRCh38->GRCh37"] == n_matches
    assert detected["relation"] == ("differ" if n_matches >= 20 else "unclear")


def test_direct_build_check_reports_weak_and_repeated_locus_evidence(shift_chains):
    ref = _reference(["shared"], [100])
    for n in (1, 20):
        ss = _stats(np.full(n, "shared"), np.full(n, 150))
        found = lift.detect_build(ss, ref)
        assert found["relation"] == "unclear"
        assert found["agreement"]["GRCh38->GRCh37"] == 1
        assert found["n_matched"]["GRCh38->GRCh37"] == n
        assert found["n_matched_loci"]["GRCh38->GRCh37"] == 1
        plain = harmonize(ss, ref, liftover=False)
        assert reference_coverage(ss, ref, plain)["reason"] == "build_mismatch"


def test_auto_build_rejects_retry_with_few_allele_matches(shift_chains):
    pos = np.arange(1, 1001) * 90
    ids = np.array([f"rs{k}" for k in range(pos.size)])
    ss = _stats(ids, pos + 50, oa=np.where(np.arange(pos.size) < 19, "C", "G"))
    ref = _reference(ids, pos)
    codes = status.new_status(len(ss))
    expected = codes.copy()
    harmonize(ss, ref, status=expected, liftover=False)
    result = harmonize(ss, ref, status=codes)
    assert len(result) == 0
    assert result.log["liftover"]["n_matched_after"] == 19
    assert result.log["liftover"]["applied"] is False
    np.testing.assert_array_equal(codes, expected)


def test_repeated_id_mapping_returns_independent_lists_and_reusable_views():
    ref = _reference(["shared", "shared", "solo"], [100, 100, 200],
                     a1=["A", "C", "A"], a2=["C", "A", "C"])
    ids = variant_indices(ref)[1]
    for values in (ids["shared"], ids.get("shared"), ids.rows("shared"),
                   next(iter(ids.items()))[1], next(iter(ids.values()))):
        values.reverse()
        assert ids["shared"] == [0, 1]
    for view in (ids.items(), ids.values()):
        assert len(view) == 2
        assert list(view) == list(view)
    ss = _stats(["shared"], [100])
    for codes in (None, status.new_status(len(ss))):
        hit = harmonize(ss, ref, status=codes)
        assert hit.var_index.tolist() == [0] and hit.beta.tolist() == [0.25]


def test_diagnose_match_uses_all_loci_and_alternate_ids():
    ss = _stats(["dup", "alias", "absent_pos"], [100, 300, 0])
    for pos in ([100, 200, 300, 400], [200, 100, 300, 400]):
        ref = _reference(["dup", "dup", "primary", "absent_pos"], pos,
                         alternate_id=np.array(["", "", "alias", ""]))
        report = diagnose_match(ss, ref)
        assert not report["build_mismatch_suspected"]
        assert report["rsid_overlap"] == 3


@pytest.mark.parametrize("id_token", ["", ".", "NA"])
def test_coverage_uses_missing_id_tokens_and_requires_a_locus_hit(id_token):
    ref = _reference(["shared", "second", "third"], [100, 200, 300])
    absent = _stats([id_token], [99])
    cov = reference_coverage(absent, ref, harmonize(absent, ref))
    assert cov["n_unmatched_id_missing"] == 1 and cov["n_unmatched_id_absent"] == 0
    assert cov["reason"] == "unmatched_rows"
    assert "present in the reference" not in coverage_message(cov)
    incompatible = _stats(["shared"], [100], ea="A", oa="G")
    cov = reference_coverage(incompatible, ref, harmonize(incompatible, ref))
    assert cov["reason"] == "rows_rejected_at_matched_locus"
    assert "the reference holds the identifier" in coverage_message(cov)
    del cov["n_unmatched_at_matched_locus"]
    assert "the reference holds the identifier" not in coverage_message(cov)


def test_position_ties_follow_reference_order_for_both_routes():
    ss = _stats([""], [100])
    ref = _reference(["direct", "strand"], [100, 100], a1=["A", "G"], a2=["C", "T"])
    for panel, expected in ((ref, 0.25), (ref.subset([1, 0]), -0.25)):
        for codes in (None, status.new_status(len(ss))):
            hit = harmonize(ss, panel, status=codes)
            assert hit.var_index.tolist() == [0] and hit.beta.tolist() == [expected]


@pytest.mark.parametrize("read, header, row", [
    (read_bim, "", "1 rs1 0 {} A C\n"),
    (read_pvar, "#CHROM POS ID REF ALT\n", "1 {} rs1 C A\n"),
])
def test_reference_positions_are_exact_and_report_invalid_tokens(tmp_path, read, header, row):
    path = tmp_path / "reference"
    path.write_text(header + row.format("9007199254740993.0") + row.format("9223372036854775807"))
    assert read(path).pos.tolist() == [9007199254740993, 9223372036854775807]
    for token in ("100.000000000000001", "100.9", "9223372036854775808", "nan", "-1", "0"):
        path.write_text(header + row.format(token))
        with pytest.raises(ValueError, match=rf"reference: line {1 + bool(header)}.*position"):
            read(path)


def test_reverse_symbolic_indels_are_unmapped(tmp_path):
    path = tmp_path / "reverse.chain"
    path.write_text("chain 1 chr1 1000 + 0 100 chr1 1000 - 0 100 1\n100\n"
                    "chain 1 chr1 1000 + 100 200 chr1 1000 + 100 200 2\n100\n")
    ss = _stats(["indel", "snp", "forward"], [20, 21, 120],
                ea=["I", "A", "I"], oa=["D", "C", "D"])
    lifted, log = lift.liftover(ss, "GRCh37", "GRCh38", chain=lift.read_chain(path))
    assert lifted.id.tolist() == ["", "snp", "forward"]
    assert lifted.pos.tolist() == [0, 980, 120]
    assert lifted.ea.tolist() == ["I", "T", "I"]
    assert log["n_symbolic_indel_unresolved"] == 1
    assert log["n_unmapped"] == 1


def test_incomplete_chain_download_reports_the_builds(tmp_path):
    class CutResponse(io.BytesIO):
        def read(self, size):
            raise IncompleteRead(b"partial", 100)

    @contextmanager
    def opener(url):
        yield CutResponse()

    with pytest.raises(ValueError, match="could not download the GRCh37 to GRCh38 chain"):
        lift.fetch_chain("GRCh37", "GRCh38", cache=tmp_path, opener=opener)
    assert list((tmp_path / "liftover").iterdir()) == []


def test_positional_only_count_checks_the_matched_rows_and_alternate_ids():
    ref = _reference(["a", "b", "c", "d"], [100, 200, 300, 400],
                     alternate_id=np.array(["", "alias", "", ""]))
    ss = _stats(["a", "alias", "absent", ".", "unmatched"], [100, 200, 300, 400, 500])
    result = harmonize(ss, ref)
    assert result.src_index.tolist() == [0, 1, 2, 3]
    assert count_positional_only_matches(ss, ref, result) == 1
    assert count_positional_only_matches(ss, ref, harmonize(ss, ref.subset([0]))) == 0
