"""Estimate weighted SES gradients, gap concentration and classification bounds.

Run with python -m college_access.concentration --input FILE --out DIRECTORY.
Only aggregate outputs are written. All probabilities are on the 0–1 scale.
"""

import argparse
import hashlib
import itertools
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .concentration_data import (
    OUTCOMES, REPLICATES, WEIGHT, WEIGHT_COLUMNS, classify, load_students,
    outcome_indicators, prepare_domain,
)


def summarize(values: np.ndarray) -> dict[str, float]:
    """Summarize full and 200 paired BRR estimates; normal pointwise interval."""
    if values.shape != (REPLICATES + 1,) or not np.isfinite(values).all():
        raise ValueError("Expected 201 finite estimates")
    estimate = float(values[0])
    se = float(np.sqrt(np.mean((values[1:] - estimate) ** 2)))
    return {"estimate": estimate, "std_error": se,
            "ci_low": estimate - 1.95996398454 * se,
            "ci_high": estimate + 1.95996398454 * se}


def group_rates(weights: np.ndarray, outcomes: np.ndarray,
                groups: np.ndarray, count: int) -> np.ndarray:
    """Return replicate-by-group-by-outcome weighted means; groups fixed."""
    rates = []
    for group in range(1, count + 1):
        mask = groups == group
        group_weights = weights[:, mask]
        totals = group_weights.sum(axis=1)
        if (totals <= 0).any():
            raise ValueError(f"Empty weighted group {group}")
        rates.append((group_weights @ outcomes[mask]) / totals[:, None])
    return np.stack(rates, axis=1)


def ratio(rates: np.ndarray) -> np.ndarray:
    """Top adjacent increment divided by full bottom-to-top gap."""
    denominator = rates[:, -1] - rates[:, 0]
    if (denominator <= 0).any():
        raise ValueError("Nonpositive concentration denominator")
    return (rates[:, -1] - rates[:, -2]) / denominator


def ratio_bounds(lower: np.ndarray, upper: np.ndarray) -> tuple:
    """Extrema over group-specific probability intervals, no monotonicity assumption."""
    if (lower > upper + 1e-12).any():
        raise ValueError("Invalid probability intervals")
    minimum_gap = lower[:, -1] - upper[:, 0]
    if (minimum_gap <= 0).any():
        raise ValueError("A feasible concentration denominator is nonpositive")
    vertices = []
    for bottom, near_top, top in itertools.product((lower, upper), repeat=3):
        vertices.append((top[:, -1] - near_top[:, -2]) /
                        (top[:, -1] - bottom[:, 0]))
    values = np.stack(vertices)
    return (values.min(axis=0), values.max(axis=0), minimum_gap,
            values.argmin(axis=0), values.argmax(axis=0))


def absolute_contrast(rates: np.ndarray) -> np.ndarray:
    """Top adjacent increment minus bottom adjacent increment."""
    return rates[:, -1] - rates[:, -2] - rates[:, 1] + rates[:, 0]


def absolute_bounds(lower: np.ndarray, upper: np.ndarray) -> tuple:
    """Bounds for the linear top-minus-bottom increment contrast."""
    low = lower[:, -1] - upper[:, -2] - upper[:, 1] + lower[:, 0]
    high = upper[:, -1] - lower[:, -2] - lower[:, 1] + upper[:, 0]
    return low, high


def rank_groups(scores: np.ndarray, weights: np.ndarray, count: int) -> np.ndarray:
    """Weighted midpoint rank groups, keeping equal scores together."""
    _, inverse = np.unique(scores, return_inverse=True)
    score_weights = np.bincount(inverse, weights=weights)
    midpoint = (np.cumsum(score_weights) - score_weights / 2) / weights.sum()
    group = np.minimum(np.floor(count * midpoint).astype(int) + 1, count)
    return group[inverse]


def decile_rates(students: pd.DataFrame, weights: np.ndarray,
                 outcomes: np.ndarray) -> np.ndarray:
    """Recompute weighted rank groups and means in each replicate."""
    scores = students["X1SES"].to_numpy(float)
    if not np.isfinite(scores).all() or (scores == -8).any():
        raise ValueError("Missing SES composite in decile sensitivity")
    results = []
    for weight in weights:
        groups = rank_groups(scores, weight, 10)
        results.append(group_rates(weight[None, :], outcomes, groups, 10)[0])
    return np.asarray(results)


def estimate(students: pd.DataFrame, imputed: bool = False) -> dict:
    """Estimate all main and robustness statistics for one participation rule."""
    destination = classify(students, imputed)
    lower, upper = outcome_indicators(destination)
    weights = students[WEIGHT_COLUMNS].to_numpy(float).T
    groups = students["ses"].to_numpy()
    low = group_rates(weights, lower, groups, 5)
    high = group_rates(weights, upper, groups, 5)
    # Nesting is necessary for the progressively restrictive interpretation.
    if (np.diff(low, axis=2) > 1e-12).any() or (np.diff(high, axis=2) > 1e-12).any():
        raise ValueError("Outcome probabilities are not nested")
    ratios = ratio(low)
    r_low, r_high, min_gap, low_vertex, high_vertex = ratio_bounds(low, high)
    absolute = absolute_contrast(low)
    a_low, a_high = absolute_bounds(low, high)
    records = {"probabilities": [], "concentration": [], "contrasts": [],
               "diagnostics": [], "deciles": [], "decile_contrast": []}
    for k, outcome in enumerate(OUTCOMES):
        for q in range(5):
            for endpoint, array in [("confirmed", low), ("possible", high)]:
                records["probabilities"].append({"outcome": outcome, "ses": q+1,
                    "endpoint": endpoint, "domain_n": int((groups == q+1).sum()),
                    **summarize(array[:, q, k])})
        measures = {"gap": low[:, -1, k] - low[:, 0, k],
                    "top_increment": low[:, -1, k] - low[:, -2, k],
                    "ratio": ratios[:, k], "ratio_lower": r_low[:, k],
                    "ratio_upper": r_high[:, k], "absolute": absolute[:, k]}
        for name, values in measures.items():
            records["concentration"].append({"outcome": outcome, "measure": name,
                                               **summarize(values)})
        records["diagnostics"].append({"outcome": outcome,
            "minimum_feasible_gap_full": min_gap[0, k],
            "minimum_feasible_gap_all_weights": min_gap[:, k].min(),
            "lower_vertex_changes": int((low_vertex[1:, k] != low_vertex[0, k]).sum()),
            "upper_vertex_changes": int((high_vertex[1:, k] != high_vertex[0, k]).sum())})
    for name, point, bound_low, bound_high in [
        ("ratio_difference", ratios, r_low, r_high),
        ("absolute_difference", absolute, a_low, a_high),
    ]:
        measures = {"confirmed": point[:, -1] - point[:, 0],
                    "lower": bound_low[:, -1] - bound_high[:, 0],
                    "upper": bound_high[:, -1] - bound_low[:, 0]}
        for endpoint, values in measures.items():
            records["contrasts"].append({"measure": name, "endpoint": endpoint,
                                         **summarize(values)})
    if not imputed:
        deciles = decile_rates(students, weights, lower)
        for k, outcome in enumerate(OUTCOMES):
            for group in range(10):
                records["deciles"].append({"outcome": outcome, "decile": group+1,
                                            **summarize(deciles[:, group, k])})
        decile_ratio = ratio(deciles)
        records["decile_contrast"].append(summarize(decile_ratio[:, -1] - decile_ratio[:, 0]))
    return records


def sha256(path: Path) -> str:
    """Hash a file in chunks without reading it entirely into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_analysis(input_path: Path, output_directory: Path) -> dict:
    """Load a Stata file and write aggregate CSVs and a provenance manifest.

    The output directory must be empty. Return the completed manifest.
    Any estimation failure is recorded and raised, not silently ignored.
    """
    output_directory.mkdir(parents=True, exist_ok=True)
    if any(output_directory.iterdir()):
        raise ValueError("Output directory must be empty")

    source_directory = Path(__file__).parent
    manifest = {
        "status": "running",
        "input": input_path.name,
        "input_sha256": sha256(input_path),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "pandas")},
        "base_commit": "373b29abd959875fac64e15f26c72b7240856a2e",
        "weight": WEIGHT,
        "replicates": REPLICATES,
        "brr_scale": 1 / REPLICATES,
        "brr_center": "full estimate",
        "code_sha256": {
            path.name: sha256(path) for path in sorted(source_directory.glob("*.py"))
        },
    }
    manifest_path = output_directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    try:
        print("Loading and validating HSLS student data...", flush=True)
        students, flow = prepare_domain(load_students(input_path))
        flow.to_csv(output_directory / "sample_flow.csv", index=False)
        tables = {}
        participation_rules = [("reported", False), ("imputed_fallback", True)]
        for label, imputed in participation_rules:
            print(f"Estimating {label} with {REPLICATES} replicates...", flush=True)
            estimates = estimate(students, imputed)
            for name, records in estimates.items():
                for record in records:
                    tables.setdefault(name, []).append({
                        "participation_source": label, **record,
                    })
        for name, rows in tables.items():
            pd.DataFrame(rows).to_csv(output_directory / f"{name}.csv", index=False)
        manifest["output_rows"] = {name: len(rows) for name, rows in tables.items()}
        manifest["output_rows"]["sample_flow"] = len(flow)
        manifest["status"] = "complete"
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = str(error)
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    contrasts = pd.DataFrame(tables["contrasts"])
    main = contrasts.loc[
        contrasts["participation_source"].eq("reported")
        & contrasts["measure"].eq("ratio_difference")
        & contrasts["endpoint"].eq("confirmed")
    ].iloc[0]
    print(f"Eligible students: {len(students):,}")
    print(f"Primary contrast: {100 * main.estimate:.2f} percentage points")
    print(f"95% CI: [{100 * main.ci_low:.2f}, {100 * main.ci_high:.2f}] pp")
    print(f"Aggregate outputs: {output_directory}")
    return manifest


def main() -> None:
    """Parse command-line paths and run the empirical analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run_analysis(args.input, args.out)


if __name__ == "__main__":
    main()
