"""Reproduce the constructed alignment and the null sample-size experiment."""

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import allelign as al
from allelign.cli import main


def null_frequency_check():
    """Keep the GWAS fixed within each replicate and vary the frequency source."""
    n, m, reps = 10_000, 2_000, 12
    ratios = {"study": [], "panel_503": [], "panel_5000": []}
    for seed in range(reps):
        rng = np.random.default_rng(seed)
        freq = rng.uniform(0.05, 0.5, m)
        genotypes = rng.binomial(2, freq, (n + 503 + 5000, m)).astype(np.float32)
        study, small, large = np.split(genotypes, [n, n + 503])
        y = rng.standard_normal(n)
        y -= y.mean()
        # OLS with an intercept, using all n individuals at every variant.
        x = study - study.mean(axis=0)
        ss = (x * x).sum(axis=0)
        beta = (x.T @ y) / ss
        se = np.sqrt(((y * y).sum() - beta**2 * ss) / (n - 2) / ss)
        for label, panel in zip(ratios, (study, small, large)):
            imputed, _ = al.impute_n_eff(se, panel.mean(axis=0) / 2, n)
            ratios[label].append(float(np.median(imputed / n)))
    return {"n": n, "variants": m, "seeds": list(range(reps)),
            "median_imputed_over_true": ratios,
            "mean": {k: float(np.mean(v)) for k, v in ratios.items()},
            "mcse": {k: float(np.std(v, ddof=1) / np.sqrt(reps)) for k, v in ratios.items()}}


def check():
    report = Path(__file__).resolve().parent
    repo = report.parent
    assert Path(al.__file__).resolve().parent.parent == report.parent, \
        "Run with this checkout's editable install so the source hashes describe the code used."
    with tempfile.TemporaryDirectory(prefix="allelign-report-") as tmp:
        root = Path(tmp)
        source = root / "gwas.tsv"
        ref = root / "ref.bim"
        output = root / "aligned.tsv"
        status = root / "status.tsv"
        source.write_text(
            "SNP\tCHR\tBP\tA1\tA2\tBETA\tSE\tN\tEAF\tINFO\n"
            "rs1\t1\t100\tA\tG\t0.2\t0.1\t10000\t0.3\t0.9\n"
            "rs2\t1\t200\tG\tA\t0.2\t0.1\t10000\t0.3\t0.9\n"
            "rs3\t1\t300\tT\tC\t0.2\t0.1\t10000\t0.3\t0.9\n"
            "rs4\t1\t400\tA\tT\t0.2\t0.1\t10000\t0.3\t0.9\n"
            "rs5\t1\t500\tA\tG\t0.2\t0\t10000\t0.3\t0.9\n"
            "rs6\t1\t600\tA\tG\t0.2\t0.1\t10000\t0.3\t0.9\n"
        )
        ref.write_text(
            "1 rs1 0 100 A G\n1 rs2 0 200 A G\n1 rs3 0 300 A G\n"
            "1 rs4 0 400 A T\n1 rs5 0 500 A G\n1 rs6 0 601 A G\n"
        )
        rc = main(["align", str(source), "--reference", str(ref), "-o", str(output),
                   "--status-out", str(status), "--no-liftover"])
        assert rc == 0
        aligned = al.read_sumstats(output)
        assert aligned.id.tolist() == ["rs1", "rs2", "rs3"]
        np.testing.assert_array_equal(aligned.beta, [0.2, -0.2, 0.2])
        np.testing.assert_array_equal(aligned.eaf, [0.3, 0.7, 0.3])
        log = json.loads(Path(f"{output}.log.json").read_text())
        assert log["status"] == {"kept": 3, "ambiguous_alleles": 1,
                                  "nonfinite": 1, "unmatched": 1}
        n_eff = al.n_eff_case_control(2000, 8000)
        assert n_eff == 6400
        paths = ["allelign/__init__.py", "allelign/cli.py", "allelign/sumstats.py",
                 "allelign/align.py", "allelign/alleles.py", "allelign/qc.py",
                 "allelign/status.py", "report/check_example.py"]
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        changed = subprocess.check_output(
            ["git", "diff", "--name-only", "HEAD", "--", "allelign"],
            cwd=repo, text=True).splitlines()
        paths = sorted(set(paths + changed))
        result = {"kind": "constructed alignment and simulated null GWAS",
                  "null_gwas": null_frequency_check(),
                  "git_commit": commit, "modified_package_files": changed,
                  "allelign": al.__version__, "n_input": 6,
                  "numpy": np.__version__,
                  "aligned_ids": aligned.id.tolist(), "beta": aligned.beta.tolist(),
                  "eaf": aligned.eaf.tolist(), "status": log["status"],
                  "case_control_n_eff": n_eff,
                  "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "reference_sha256": hashlib.sha256(ref.read_bytes()).hexdigest(),
                  "source_sha256": {p: hashlib.sha256((repo / p).read_bytes()).hexdigest()
                                    for p in paths if (repo / p).is_file()}}
    (report / "evidence").mkdir(exist_ok=True)
    (report / "evidence" / "example.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Report example passed: 6 input rows, 3 aligned; sign, frequency and reasons agree.")


if __name__ == "__main__":
    check()
