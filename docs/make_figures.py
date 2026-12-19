"""Draw the GWAS alignment schematic at a 132 mm print width."""

from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as PlotPath


# Positions are in millimetres on the printed page.
WIDTH, HEIGHT = 132, 62
STAGES = [
    ("Input", "GWAS statistics", "Local file or accession", 24, 53, False),
    ("Reference", "Reference variants", "Genome build, loci, alleles", 108, 53, False),
    ("Read", "Read", "Alleles, effects, SE, N", 24, 32, False),
    ("QC", "Filter rows", "Validity, duplicates,\nN, MAF, INFO", 66, 32, False),
    ("Align", "Align", "Check loci and orient\neffects to reference A1", 108, 32, False),
    ("Checks", "Optional checks", "Frequency, dosage SD, LD", 66, 11, True),
    ("Output", "Aligned effects", "Coverage and drop reasons", 108, 11, False),
]
CONNECTIONS = [
    ("Input", "Read", ((24, 46), (24, 39)), False),
    ("Reference", "Align", ((108, 46), (108, 39)), False),
    ("Read", "QC", ((41, 32), (49, 32)), False),
    ("QC", "Align", ((83, 32), (91, 32)), False),
    ("Align", "Output", ((108, 25), (108, 18)), False),
    ("Align", "Checks", ((96, 25), (96, 21.5), (66, 21.5), (66, 18)), True),
    ("Checks", "Output", ((83, 11), (91, 11)), True),
]


@contextmanager
def draw():
    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 6.5,
        "pdf.fonttype": 42,
    }):
        fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(0, HEIGHT))
        ax.axis("off")
        ink = "#263747"
        for _, title, body, x, y, optional in STAGES:
            ax.add_patch(FancyBboxPatch(
                (x - 17, y - 7), 34, 14, boxstyle="round,pad=0,rounding_size=1.5",
                facecolor="white" if optional else "#f0f3f5", edgecolor=ink,
                linewidth=0.6, linestyle="--" if optional else "-"))
            ax.text(x, y + 3.1, title, ha="center", va="center",
                    color=ink, fontweight="bold", fontsize=7)
            ax.text(x, y - 2, body, ha="center", va="center", color=ink)
        for _, _, points, optional in CONNECTIONS:
            ax.add_patch(FancyArrowPatch(
                path=PlotPath(points), arrowstyle="-|>", color=ink,
                linewidth=0.65, linestyle="--" if optional else "-",
                mutation_scale=7))
        try:
            yield fig
        finally:
            plt.close(fig)


def main(out=None):
    if out is None:
        out = Path(__file__).resolve().parent / "figures"
    out.mkdir(exist_ok=True)
    with draw() as fig:
        fig.savefig(out / "method_outline.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "method_outline.png", dpi=320)


if __name__ == "__main__":
    main()
