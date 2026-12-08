"""Generate the two paper figures from completed aggregate CSV files.

Read probabilities.csv and concentration.csv; save two PNGs. No student data
or additional statistical estimation is needed.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {"any": "Any college", "four_year": "First four-year",
          "moderate_or_high": "First moderate/high selectivity",
          "highly_selective": "First highly selective"}


def make_figures(run_directory: Path, output_directory: Path) -> None:
    """Render two figures from completed aggregate CSVs, without duplicating tables."""
    manifest = json.loads((run_directory / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Cannot report an incomplete run")
    output_directory.mkdir(parents=True, exist_ok=True)
    if any(output_directory.iterdir()):
        raise ValueError("Figure output directory must be empty")
    probabilities = pd.read_csv(run_directory / "probabilities.csv")
    main = probabilities.query("participation_source == 'reported'").copy()
    confirmed = main.query("endpoint == 'confirmed'")
    concentration = pd.read_csv(run_directory / "concentration.csv")
    concentration = concentration.query("participation_source == 'reported'")
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for outcome, label in LABELS.items():
        rows = confirmed.loc[confirmed.outcome.eq(outcome)].sort_values("ses")
        ax.plot(rows.ses, 100*rows.estimate, marker="o", linewidth=1.8, label=label)
    ax.set(xlabel="Baseline socioeconomic quintile", ylabel="Confirmed attendance (%)",
           xticks=range(1, 6), ylim=(0, 100), title="Socioeconomic gradients in college attendance")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=.2)
    fig.savefig(output_directory / "figure1_gradients.png", dpi=220)
    plt.close(fig)
    rows = concentration.query("measure == 'ratio'").set_index("outcome").loc[list(LABELS)]
    points = rows.estimate.to_numpy()*100
    errors = np.vstack([points - rows.ci_low.to_numpy()*100,
                        rows.ci_high.to_numpy()*100 - points])
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    ax.errorbar(points, np.arange(4), xerr=errors, fmt="o", capsize=4)
    ax.axvline(25, linestyle="--", color="gray", label="Equal adjacent increments")
    ax.set(yticks=np.arange(4), yticklabels=list(LABELS.values()),
           xlabel="Q4–Q5 increment / Q1–Q5 gap (%)", xlim=(min(0, 100 * rows.ci_low.min()), max(100, 100 * rows.ci_high.max())),
           title="Upper-end share of the SES attendance gap")
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=.2)
    fig.savefig(output_directory / "figure2_concentration.png", dpi=220)
    plt.close(fig)


def main() -> None:
    """Generate exhibits from completed aggregate outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    make_figures(args.run, args.out)


if __name__ == "__main__":
    main()
