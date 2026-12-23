"""Chain-file liftover, build detection and the automatic check in harmonize.

Synthetic chain files stand in for UCSC's, and a fake opener serves the
download, so the suite stays offline.
"""
import hashlib
import io
import warnings
from contextlib import contextmanager

import numpy as np
import pytest

import allelign
from allelign import lift as lo
from allelign.sumstats import Sumstats
from allelign.variants import Variants

# Source chr1 [100, 200) -> target chr1 [150, 250), gap, [250, 350) -> [300, 400);
# source chr2 [0, 100) -> target chr3 reverse strand at [500, 600).
CHAIN_TEXT = (
    "chain 1000 chr1 1000 + 100 350 chr1 1200 + 150 400 1\n"
    "100 50 50\n"
    "100\n"
    "\n"
    "chain 500 chr2 1000 + 0 100 chr3 2000 - 500 600 2\n"
    "100\n")


def _chain_file(tmp_path, text=CHAIN_TEXT, name="test.over.chain"):
    path = tmp_path / name
    path.write_text(text)
    return path


def _shift_chain(tmp_path, shift, name):
    """chr1 [0, 1e7) moved by ``shift`` (a stand-in for a GRCh37/GRCh38 chain)."""
    start = max(0, shift)
    text = (f"chain 1 chr1 100000000 + {max(0, -shift)} {max(0, -shift) + 10_000_000} "
            f"chr1 100000000 + {start} {start + 10_000_000} 1\n10000000\n")
    return lo.read_chain(_chain_file(tmp_path, text, name))


def _sumstats(ids, chrom, pos, ea, oa, beta=None):
    n = len(ids)
    beta = np.full(n, 0.1) if beta is None else np.asarray(beta, dtype=float)
    return Sumstats(np.asarray(ids, dtype=str), np.asarray(chrom, dtype=str),
                    np.asarray(pos, dtype=np.int64), np.asarray(ea, dtype=str),
                    np.asarray(oa, dtype=str), beta, np.full(n, 0.01),
                    np.full(n, 10_000.0), np.full(n, 0.3), np.ones(n))


def test_lift_positions_follows_blocks_gaps_and_reverse_strand(tmp_path):
    chain = lo.read_chain(_chain_file(tmp_path))
    chrom = np.array(["1", "chr1", "1", "1", "2", "2", "5", "1"])
    pos = np.array([101, 200, 201, 251, 1, 100, 10, 0])
    out_chrom, out_pos, reverse, mapped = lo.lift_positions(chain, chrom, pos)
    assert out_chrom.tolist() == ["1", "1", "", "1", "3", "3", "", ""]
    assert out_pos.tolist() == [151, 250, 0, 301, 1500, 1401, 0, 0]
    assert reverse.tolist() == [False, False, False, False, True, True, False, False]
    assert mapped.tolist() == [True, True, False, True, True, True, False, False]


def test_lift_positions_drops_non_primary_contigs(tmp_path):
    text = "chain 1 chr1 1000 + 0 100 chr1_KI270706v1_random 500 + 0 100 1\n100\n"
    chain = lo.read_chain(_chain_file(tmp_path, text))
    _, out_pos, _, mapped = lo.lift_positions(chain, ["1"], [10])
    assert not mapped[0] and out_pos[0] == 0


def test_read_chain_refuses_overlapping_blocks(tmp_path):
    text = ("chain 2 chr1 1000 + 0 100 chr1 1000 + 0 100 1\n100\n"
            "chain 1 chr1 1000 + 50 150 chr1 1000 + 500 600 2\n100\n")
    with pytest.raises(ValueError, match="overlapping"):
        lo.read_chain(_chain_file(tmp_path, text))


def test_liftover_preserves_row_order_and_the_input(tmp_path):
    chain = lo.read_chain(_chain_file(tmp_path))
    ss = _sumstats(["rs1", "rs2", "rs3", "rs4"], ["1", "2", "1", ""], [101, 1, 201, 0],
                   ["A", "C", "G", "T"], ["G", "T", "C", "C"])
    lifted, log = lo.liftover(ss, "GRCh37", "GRCh38", chain=chain)
    assert len(lifted.id) == 4
    assert lifted.chrom.tolist() == ["1", "3", "", ""]
    assert lifted.pos.tolist() == [151, 1500, 0, 0]
    # Reverse strand: alleles reverse-complemented, so beta counts the same allele.
    assert lifted.ea.tolist() == ["A", "G", "G", "T"]
    assert lifted.oa.tolist() == ["G", "A", "C", "C"]
    np.testing.assert_array_equal(lifted.beta, ss.beta)
    # The unmappable row can no longer match; the row without coordinates is kept.
    assert lifted.id.tolist() == ["rs1", "rs2", "", "rs4"]
    assert ss.id.tolist() == ["rs1", "rs2", "rs3", "rs4"]
    assert ss.ea.tolist() == ["A", "C", "G", "T"]
    assert lifted.id.dtype == lifted.ea.dtype == lifted.oa.dtype == object
    assert log["n_lifted"] == 2 and log["n_reverse_strand"] == 1
    assert log["n_unmapped"] == 1 and log["n_without_coordinates"] == 1


def test_liftover_places_multibase_variants_by_their_interval(tmp_path):
    chain = lo.read_chain(_chain_file(tmp_path))
    # chr2 bases 10-11 land on chr3 1491-1490 (reversed): AG/CC becomes CT/GG
    # starting at 1490, its lower end. A reversed indel cannot be re-anchored
    # without the reference, and an interval across the chr1 gap is not whole.
    ss = _sumstats(["mnp", "fwd", "indel", "gap"], ["2", "1", "2", "1"],
                   [10, 120, 20, 200], ["AG", "AGT", "AC", "AC"],
                   ["CC", "A", "A", "GT"])
    lifted, log = lo.liftover(ss, "GRCh37", "GRCh38", chain=chain)
    assert lifted.chrom.tolist() == ["3", "1", "", ""]
    assert lifted.pos.tolist() == [1490, 170, 0, 0]
    assert lifted.ea.tolist()[:2] == ["CT", "AGT"]
    assert lifted.oa.tolist()[:2] == ["GG", "A"]
    assert lifted.id.tolist() == ["mnp", "fwd", "", ""]
    assert log["n_multibase"] == 4 and log["n_multibase_unresolved"] == 2
    assert log["n_lifted"] == 2 and log["n_unmapped"] == 2


def test_liftover_records_the_target_build_of_a_scoring_file(tmp_path):
    from allelign.weights import ScoringFile
    chain = lo.read_chain(_chain_file(tmp_path))
    sf = ScoringFile(id=np.array(["rs1"], dtype=object),
                     chrom=np.array(["1"], dtype=object),
                     pos=np.array([101]), ea=np.array(["A"], dtype=object),
                     oa=np.array(["G"], dtype=object), weight=np.array([0.2]),
                     meta={"genome_build": "GRCh37"},
                     log={"build_used": "GRCh37"})
    lifted, _ = lo.liftover(sf, "GRCh37", "GRCh38", chain=chain)
    assert lifted.genome_build == "GRCh38"
    assert lifted.log["build_lifted_from"] == "GRCh37"
    assert sf.genome_build == "GRCh37"


class _FakeResponse(io.BytesIO):
    pass


def _fake_opener(payload, calls):
    @contextmanager
    def opener(url, method="GET", timeout=None):
        calls.append(url)
        yield _FakeResponse(payload)
    return opener


def test_fetch_chain_downloads_once_and_checks_the_checksum(tmp_path, monkeypatch):
    payload = CHAIN_TEXT.encode()
    url = "https://example.org/fake.over.chain"
    monkeypatch.setitem(lo.CHAIN_FILES, ("GRCh37", "GRCh38"),
                        (url, hashlib.sha256(payload).hexdigest()))
    calls = []
    first = lo.fetch_chain("hg19", "hg38", cache=tmp_path, opener=_fake_opener(payload, calls))
    second = lo.fetch_chain("GRCh37", "GRCh38", cache=tmp_path, opener=_fake_opener(payload, calls))
    assert first == second == tmp_path / "liftover" / "fake.over.chain"
    assert calls == [url]
    # A cached copy of the file UCSC replaced needs no download; any other does.
    first.write_bytes(b"replaced")
    monkeypatch.setitem(lo._REPLACED_SHA256, ("GRCh37", "GRCh38"), hashlib.sha256(b"replaced").hexdigest())
    lo.fetch_chain("GRCh37", "GRCh38", cache=tmp_path, opener=_fake_opener(payload, calls))
    assert calls == [url] and first.read_bytes() == b"replaced"
    first.write_bytes(b"damaged")
    lo.fetch_chain("GRCh37", "GRCh38", cache=tmp_path, opener=_fake_opener(payload, calls))
    assert calls == [url, url] and first.read_bytes() == payload
    # The replaced file is valid in its own direction only.
    monkeypatch.setitem(lo.CHAIN_FILES, ("GRCh38", "GRCh37"), lo.CHAIN_FILES["GRCh37", "GRCh38"])
    first.write_bytes(b"replaced")
    lo.fetch_chain("GRCh38", "GRCh37", cache=tmp_path, opener=_fake_opener(payload, calls))
    assert calls == [url] * 3 and first.read_bytes() == payload
    first.unlink()
    with pytest.raises(ValueError, match="SHA-256"):
        lo.fetch_chain("GRCh37", "GRCh38", cache=tmp_path,
                       opener=_fake_opener(b"not a chain", []))
    assert not first.exists()


def _install_shift_chains(monkeypatch, tmp_path, shift=50):
    """GRCh37 -> GRCh38 adds ``shift`` on chr1; GRCh38 -> GRCh37 subtracts it."""
    chains = {("GRCh37", "GRCh38"): _shift_chain(tmp_path, shift, "up.chain"),
              ("GRCh38", "GRCh37"): _shift_chain(tmp_path, -shift, "down.chain")}
    monkeypatch.setattr(lo, "load_chain", lambda s, t, **_: chains[(s, t)])


def _reference(n, step=1000):
    ids = np.array([f"rs{i}" for i in range(n)])
    pos = np.arange(1, n + 1, dtype=np.int64) * step
    return Variants(chrom=np.full(n, "1"), id=ids, pos=pos,
                    a1=np.full(n, "A"), a2=np.full(n, "G")).freeze()


def test_detect_build_names_both_builds(tmp_path, monkeypatch):
    _install_shift_chains(monkeypatch, tmp_path)
    ref = _reference(3000)
    same = _sumstats(ref.id, ref.chrom, ref.pos, ref.a1, ref.a2)
    assert lo.detect_build(same, ref)["relation"] == "same"
    moved = _sumstats(ref.id, ref.chrom, ref.pos + 50, ref.a1, ref.a2)
    found = lo.detect_build(moved, ref)
    assert found["relation"] == "differ"
    assert (found["sumstats_build"], found["reference_build"]) == ("GRCh38", "GRCh37")
    assert found["agreement"]["GRCh38->GRCh37"] == pytest.approx(1.0)
    assert found["agreement"]["as_is"] == 0.0


def test_harmonize_lifts_a_build_mismatch_automatically(tmp_path, monkeypatch):
    _install_shift_chains(monkeypatch, tmp_path)
    ref = _reference(3000)
    rng = np.random.default_rng(3)
    beta = rng.normal(size=3000)
    ss = _sumstats(ref.id, ref.chrom, ref.pos + 50, ref.a1, ref.a2, beta)
    plain = allelign.harmonize(ss, ref, liftover=False)
    assert len(plain) == 0
    with pytest.warns(RuntimeWarning, match="lifted 3,000 of 3,000 rows"):
        h = allelign.harmonize(ss, ref)
    assert len(h) == 3000
    np.testing.assert_array_equal(h.src_index, np.arange(3000))
    np.testing.assert_allclose(h.beta, beta)
    record = h.log["liftover"]
    assert record["applied"] and record["n_matched_before"] == 0
    assert (record["source"], record["target"]) == ("GRCh38", "GRCh37")


def test_harmonize_lifts_an_identifier_less_file(tmp_path, monkeypatch):
    _install_shift_chains(monkeypatch, tmp_path)
    ref = _reference(12_000, step=500)
    ids = np.array([f"1:{p + 50}" for p in ref.pos])
    ss = _sumstats(ids, ref.chrom, ref.pos + 50, ref.a1, ref.a2)
    with pytest.warns(RuntimeWarning, match="GRCh38 and the reference on GRCh37"):
        h = allelign.harmonize(ss, ref)
    assert len(h) == 12_000


def test_liftover_counts_shared_ids_in_a_dense_sample(tmp_path, monkeypatch):
    _install_shift_chains(monkeypatch, tmp_path, shift=37)
    n = 36_000
    rows = np.sort(np.random.default_rng(123).choice(n, 1200, replace=False))
    ids = np.array([f"rs{i}" for i in range(n)])
    pos = np.arange(1, n + 1) * 100
    ref = Variants(chrom=np.full(rows.size, "1"), id=ids[rows], pos=pos[rows],
                   a1=np.full(rows.size, "A"), a2=np.full(rows.size, "G")).freeze()
    ss = _sumstats(ids, np.full(n, "1"), pos + 37,
                   np.full(n, "A"), np.full(n, "G"))
    before = allelign.harmonize(ss, ref, liftover=False)
    assert allelign.reference_coverage(ss, ref, before)["build_mismatch_suspected"]
    with pytest.warns(RuntimeWarning, match="lifted"):
        lifted = allelign.harmonize(ss, ref)
    np.testing.assert_array_equal(lifted.src_index, rows)


@pytest.fixture
def partial_liftover(tmp_path, monkeypatch):
    _install_shift_chains(monkeypatch, tmp_path)
    monkeypatch.setattr(lo, "detect_build", lambda *args, **kwargs: {
        "relation": "differ", "sumstats_build": "GRCh38",
        "reference_build": "GRCh37"})

    def align(rejection="allele", n_reference=2400):
        ref = _reference(n_reference)
        ss = _sumstats(ref.id[:1200], ref.chrom[:1200].copy(), ref.pos[:1200] + 50,
                       ref.a1[:1200], ref.a2[:1200].copy())
        if rejection == "allele":
            ss.oa[800:] = "C"
        elif rejection == "mixed":
            ss.pos[800:] += 100
        else:
            ss.chrom[800:] = "5"
        original = (ss.id.copy(), ss.chrom.copy(), ss.pos.copy())
        with pytest.warns(RuntimeWarning, match="lifted"):
            h = allelign.harmonize(ss, ref)
        assert len(h) == 800
        for before, after in zip(original, (ss.id, ss.chrom, ss.pos)):
            np.testing.assert_array_equal(before, after)
        return ss, ref, h

    return align


@pytest.mark.parametrize("rejection", ["allele", "mixed", "unmapped"])
def test_coverage_diagnoses_the_lifted_rows(partial_liftover, rejection):
    ss, ref, h = partial_liftover(rejection)
    coverage = allelign.reference_coverage(ss, ref, h)
    lifted, _ = lo.liftover(ss, "GRCh38", "GRCh37")
    lifted_h = allelign.harmonize(lifted, ref, liftover=False)
    expected = allelign.reference_coverage(lifted, ref, lifted_h)
    assert coverage == expected
    assert coverage["n_unmatched_rows"] == 400
    assert coverage["build_mismatch_suspected"] is (rejection == "mixed")
    assert coverage["n_unmatched_id_elsewhere"] == (400 if rejection == "mixed" else 0)
    assert coverage["n_unmatched_id_missing"] == (400 if rejection == "unmapped" else 0)
    assert h.log["liftover"]["n_unmapped"] == (400 if rejection == "unmapped" else 0)
    if rejection == "mixed":
        assert "801100" in coverage["examples"][0]
    coverage["examples"].append("caller edit")
    assert "caller edit" not in h.log["liftover"]["unmatched"]["examples"]


def test_lifted_coverage_handles_full_reference_and_validity_counts(partial_liftover):
    from allelign.align import _reference_coverage
    ss, ref, h = partial_liftover(n_reference=1200)
    assert allelign.reference_coverage(ss, ref, h)["reason"] == "adequate_coverage"
    coverage = _reference_coverage(ss, ref, h, n_reference=2400,
                                   n_matched=700, n_invalid=100)
    assert coverage["n_matched"] == 700
    assert coverage["n_unmatched_rows"] == 400
    assert coverage["build_mismatch_suspected"] is False


@pytest.mark.parametrize("cached", [None, {}, {"n_unmatched_rows": -1}])
def test_lifted_coverage_without_a_valid_diagnosis_stays_conservative(partial_liftover, cached):
    ss, ref, h = partial_liftover()
    h.log["liftover"]["unmatched"] = cached
    assert allelign.reference_coverage(ss, ref, h)["build_mismatch_suspected"] is True


def test_harmonize_leaves_well_matched_and_small_inputs_alone(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the build check must not run")
    monkeypatch.setattr(lo, "detect_build", refuse)
    ref = _reference(3000)
    same = _sumstats(ref.id, ref.chrom, ref.pos, ref.a1, ref.a2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        h = allelign.harmonize(same, ref)
    assert len(h) == 3000 and "liftover" not in h.log
    small = _sumstats(ref.id[:500], ref.chrom[:500], ref.pos[:500] + 50, ref.a1[:500], ref.a2[:500])
    assert len(allelign.harmonize(small, ref)) == 0


def test_harmonize_keeps_the_alignment_when_the_build_check_fails(monkeypatch):
    def offline(*args, **kwargs):
        raise ValueError("network unreachable")
    monkeypatch.setattr(lo, "load_chain", offline)
    ref = _reference(3000)
    ss = _sumstats(ref.id, ref.chrom, ref.pos + 50, ref.a1, ref.a2)
    with pytest.warns(RuntimeWarning, match="build check failed"):
        h = allelign.harmonize(ss, ref)
    assert len(h) == 0 and h.log["liftover"]["applied"] is False


def test_harmonize_rejects_an_unknown_liftover_mode():
    ref = _reference(10)
    with pytest.raises(ValueError, match="liftover"):
        allelign.harmonize(_sumstats(ref.id, ref.chrom, ref.pos, ref.a1, ref.a2), ref,
                           liftover="always")


def test_cli_output_build_follows_an_automatic_liftover(tmp_path, monkeypatch):
    # Only the sumstats build is declared; the automatic check lifts the rows
    # to the reference's coordinates, so the output is on that build.
    import json
    from allelign.cli import main
    _install_shift_chains(monkeypatch, tmp_path)
    ref = _reference(2000)
    gwas = tmp_path / "gwas.tsv"
    with open(gwas, "w") as fh:
        fh.write("SNP\tCHR\tBP\tA1\tA2\tBETA\tSE\tN\n")
        for vid, p in zip(ref.id, ref.pos):
            fh.write(f"{vid}\t1\t{p + 50}\tA\tG\t0.1\t0.01\t1000\n")
    bim = tmp_path / "ref.bim"
    bim.write_text("".join(f"1\t{v}\t0\t{p}\tA\tG\n" for v, p in zip(ref.id, ref.pos)))
    out = tmp_path / "aligned.tsv"
    with pytest.warns(RuntimeWarning, match="GRCh38 and the reference on GRCh37"):
        assert main(["align", str(gwas), "--reference", str(bim), "-o", str(out),
                     "--sumstats-build", "GRCh38"]) == 0
    build = json.loads((tmp_path / "aligned.tsv.log.json").read_text())["build"]
    assert build["output"] == "GRCh37" and build["lifted_from"] == "GRCh38"
    assert build["declared"] == "GRCh38" and build["status"] == "lifted"


def test_a_lifted_retry_keeps_the_callers_status_codes(tmp_path, monkeypatch):
    from allelign import status as st
    _install_shift_chains(monkeypatch, tmp_path)
    ref = _reference(3000)
    ss = _sumstats(ref.id, ref.chrom, ref.pos + 50, ref.a1, ref.a2)
    status = st.new_status(3000)
    status[7] = st.NONFINITE
    with pytest.warns(RuntimeWarning, match="lifted"):
        h = allelign.harmonize(ss, ref, status=status)
    assert status[7] == st.NONFINITE
    assert np.count_nonzero(status) == 1 and len(h) == 3000
