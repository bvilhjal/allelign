"""Draw Figure 1. Run from the repository root with a Matplotlib installation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def main():
    out = Path(__file__).resolve().parent / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "text.color": "#233247", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.3, 2.85))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 6.3), ylim=(0, 2.85))
    ax.axis("off")

    def box(x, y, w, h, fill, dashed=False):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07",
            facecolor=fill, edgecolor="#8c9aa8", linewidth=0.8,
            linestyle="--" if dashed else "-"))

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops={
            "arrowstyle": "-|>", "color": "#627589", "lw": 1,
            "shrinkA": 1, "shrinkB": 1, "mutation_scale": 9})

    ax.text(0.10, 2.70, "GWAS summary statistics", ha="left", fontsize=9,
            weight="bold")
    ax.text(0.10, 2.48, "Local file or public accession", ha="left", fontsize=8)
    arrow((0.82, 2.39), (0.82, 2.13))

    box(3.24, 2.38, 2.96, 0.39, "#edf1f5")
    ax.text(4.72, 2.575, "Reference: build, loci, alleles; AF / LD", ha="center",
            va="center", fontsize=8.3)
    arrow((3.91, 2.38), (3.91, 2.13))
    arrow((5.48, 2.38), (5.48, 2.13))

    steps = [
        (0.10, "1  Read", "Map columns\nlog(OR), SE, N", "#edf4fb"),
        (1.67, "2  Filter rows", "Finite values\nDuplicates, N\nMAF, INFO", "#edf4fb"),
        (3.24, "3  Align", "Check build / locus\nOrient to allele a1\nDrop ambiguity", "#e9f4f0"),
        (4.81, "4  Check", "AF and dosage SD\nLD consistency\nExplicit calls", "#faf4e9"),
    ]
    for i, (x, title, body, fill) in enumerate(steps):
        box(x, 0.95, 1.39, 1.16, fill, dashed=i == 3)
        ax.text(x + 0.695, 1.87, title, ha="center", weight="bold", fontsize=10)
        ax.text(x + 0.695, 1.40, body, ha="center", va="center", fontsize=8.1,
                linespacing=1.5)
        if i < 3:
            arrow((x + 1.39, 1.54), (steps[i + 1][0], 1.54))

    arrow((5.505, 0.95), (5.505, 0.71))
    box(0.10, 0.15, 6.10, 0.54, "#f3f5f7")
    ax.text(3.15, 0.50, "Effects counting reference allele a1 + source / reference indices",
            ha="center", va="center", fontsize=9, weight="bold")
    ax.text(3.15, 0.29, "Retain coverage, settings and drop reasons alongside the aligned table",
            ha="center", va="center", fontsize=8.3)
    fig.savefig(out / "method_outline.pdf", metadata={"CreationDate": None,
                                                      "ModDate": None})
    fig.savefig(out / "method_outline.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
