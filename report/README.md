# Allelign methods report

[Read the PDF](allelign_methods.pdf). The [Markdown](allelign_methods.md) and
[LaTeX](allelign_methods.tex) contain the same report; edit them together.
Figure 1 is a conceptual schematic, generated as vector PDF and PNG.

Use an editable installation of the Git checkout and install Matplotlib.
Run these commands from the repository root so the evidence records the
revision that supplied the package.

```bash
python report/make_figures.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python report/check_example.py
tectonic --outdir report report/allelign_methods.tex
```

The figure uses the guide's drawing script. The checks use NumPy and
Allelign. The [evidence file](evidence/example.json) records the source
revision, package edits, input hashes and outputs. The six-row alignment
checks allele direction and exclusion reasons. A separate null simulation
holds each GWAS fixed and changes only the source of the allele frequencies.
Supplement B reports the mean and Monte Carlo standard error of 12
replicate medians. No external data are required.
