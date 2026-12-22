"""Private names a sibling imports from allelign, pinned here without the sibling.

ldpred3 binds these underscore names directly (its ``harmonize``, ``prepare``,
``qc``, ``scale``, ``sumstats`` and ``weights`` modules). They are not part of
allelign's public API, but renaming or removing one breaks every fresh
ldpred3 install. ``test_parity_ldpred3.py`` would catch it only where ldpred3
is installed; this check runs everywhere. Update the list together with the
consumer, never by deleting a name the consumer still imports.
"""

import importlib

import pytest

LDPRED3_PRIVATE_IMPORTS = {
    "allelign._common": [
        "atomic_text", "finite_control", "integer_at_least", "validate_seed"],
    "allelign.align": [
        "_CACHE_ATTR", "_INDEX_CACHE_LOCK", "_ReferenceLoci", "_factorize",
        "_query_locus", "_reference_coverage", "_rows", "_variant_indices"],
    "allelign.ldcheck": [
        "_SPLIT_HALF_CACHE_BYTES", "_SplitHalfWindows", "_at_median_n",
        "_check_n_eff", "_precision_apply",
        "_split_half_apply", "_split_half_groups", "_split_half_tiles",
        "_window_has_neighbor", "_window_ld"],
    "allelign.qc": ["_autosome_mask"],
    "allelign.sumstats": ["_n_eff_scalar_value"],
}


@pytest.mark.parametrize("module_name", sorted(LDPRED3_PRIVATE_IMPORTS))
def test_ldpred3_private_imports_resolve(module_name):
    module = importlib.import_module(module_name)
    missing = [name for name in LDPRED3_PRIVATE_IMPORTS[module_name]
               if not hasattr(module, name)]
    assert not missing, f"{module_name}: {missing}"


def test_public_reexports_and_shared_controls():
    import allelign
    from allelign import _common as controls

    for name in ("Sumstats", "Harmonized", "read_sumstats", "harmonize",
                 "impute_n_eff", "reference_coverage", "gwas_af_on_counted_allele",
                 "rescale_n_eff", "n_eff_case_control", "write_weights", "read_weights"):
        assert name in allelign.__all__ and callable(getattr(allelign, name))
    for value in (True, [1], "x"):
        with pytest.raises(ValueError, match="level must be a finite number"):
            controls.finite_control("level", value)
    for count in (True, 1.5, 0):
        with pytest.raises(ValueError, match="workers must be an integer"):
            controls.integer_at_least("workers", count, 1)
    with pytest.raises(ValueError, match="verbose must be a boolean"):
        controls.validate_boolean(verbose=1)
    for seed in (-1, 2**32, False):
        with pytest.raises(ValueError, match="seed must be an integer"):
            controls.validate_seed(seed)
