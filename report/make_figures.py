"""Build the report's copy of Figure 1 from the guide's drawing script."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    report = Path(__file__).resolve().parent
    figure = run_path(str(report.parent / "docs" / "make_figures.py"))
    figure["main"](report / "figures")
