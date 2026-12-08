"""Estimate attendance-gap concentration and sensitivity to missing outcomes.

Group probabilities are arrays indexed by weight, SES group and outcome.
All contrasts are calculated separately for each weight before inference.
Returns aggregate table records; does not read or write files.
"""

import itertools

import numpy as np
import pandas as pd

from .prepare_data import (
    OUTCOMES,
    WEIGHT_COLUMNS,
    attendance_indicators,
    classify_destinations,
)
from .survey_statistics import brr_summary, weighted_group_rates, weighted_rank_groups


def concentration_ratio(rates: np.ndarray) -> np.ndarray:
    """Top adjacent increment divided by full bottom-to-top gap."""
    denominator = rates[:, -1] - rates[:, 0]
    if (denominator <= 0).any():
        raise ValueError("Nonpositive concentration denominator")
    return (rates[:, -1] - rates[:, -2]) / denominator


def concentration_bounds(lower: np.ndarray, upper: np.ndarray) -> tuple:
    """Return lower/upper ratios, minimum gap and optimizing vertex indices.

    With a positive denominator, extrema occur at the eight corners of the
    Q1, Q4, Q5 probability intervals. No monotonicity assumption is imposed.
    """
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


def weighted_decile_rates(
    students: pd.DataFrame, weights: np.ndarray, outcomes: np.ndarray
) -> np.ndarray:
    """Recompute weighted rank groups and means in each replicate."""
    scores = students["X1SES"].to_numpy(float)
    if not np.isfinite(scores).all() or (scores == -8).any():
        raise ValueError("Missing SES composite in decile sensitivity")
    results = []
    for weight in weights:
        groups = weighted_rank_groups(scores, weight, 10)
        results.append(weighted_group_rates(weight[None, :], outcomes, groups, 10)[0])
    return np.asarray(results)


def estimate_attendance_gaps(students: pd.DataFrame, imputed: bool = False) -> dict:
    """Return table records for one attendance rule, in probability/ratio units.

    The first row of every estimate array uses full weights; the remaining
    rows use all matched BRR weights. Columns follow the fixed OUTCOMES order.
    """
    destinations = classify_destinations(students, imputed)
    confirmed, possible = attendance_indicators(destinations)
    weights = students[WEIGHT_COLUMNS].to_numpy(float).T
    quintiles = students["ses"].to_numpy()
    confirmed_rates = weighted_group_rates(weights, confirmed, quintiles, 5)
    possible_rates = weighted_group_rates(weights, possible, quintiles, 5)

    # Successively restrictive outcomes cannot have larger probabilities.
    if (np.diff(confirmed_rates, axis=2) > 1e-12).any() or (
        np.diff(possible_rates, axis=2) > 1e-12
    ).any():
        raise ValueError("Outcome probabilities are not nested")

    ratios = concentration_ratio(confirmed_rates)
    ratio_lower, ratio_upper, minimum_gap, lower_vertex, upper_vertex = (
        concentration_bounds(confirmed_rates, possible_rates)
    )
    absolute = absolute_contrast(confirmed_rates)
    absolute_lower, absolute_upper = absolute_bounds(confirmed_rates, possible_rates)

    records = {
        "probabilities": [],
        "concentration": [],
        "contrasts": [],
        "diagnostics": [],
        "deciles": [],
        "decile_contrast": [],
    }
    # Retain the existing CSV labels and row order for direct replication.
    for outcome_index, outcome in enumerate(OUTCOMES):
        k = outcome_index
        for group_index in range(5):
            quintile = group_index + 1
            group_size = int((quintiles == quintile).sum())
            for endpoint, rates in [
                ("confirmed", confirmed_rates), ("possible", possible_rates)
            ]:
                records["probabilities"].append({
                    "outcome": outcome,
                    "ses": quintile,
                    "endpoint": endpoint,
                    "domain_n": group_size,
                    **brr_summary(rates[:, group_index, k]),
                })
        measures = {
            "gap": confirmed_rates[:, -1, k] - confirmed_rates[:, 0, k],
            "top_increment": confirmed_rates[:, -1, k] - confirmed_rates[:, -2, k],
            "ratio": ratios[:, k],
            "ratio_lower": ratio_lower[:, k],
            "ratio_upper": ratio_upper[:, k],
            "absolute": absolute[:, k],
        }
        for name, values in measures.items():
            records["concentration"].append({
                "outcome": outcome, "measure": name, **brr_summary(values)
            })
        records["diagnostics"].append({
            "outcome": outcome,
            "minimum_feasible_gap_full": minimum_gap[0, k],
            "minimum_feasible_gap_all_weights": minimum_gap[:, k].min(),
            "lower_vertex_changes": int((lower_vertex[1:, k] != lower_vertex[0, k]).sum()),
            "upper_vertex_changes": int((upper_vertex[1:, k] != upper_vertex[0, k]).sum()),
        })

    # Compare highly selective (last column) with any attendance (first).
    # Relaxing cross-outcome nesting gives conservative difference bounds.
    for name, point, lower, upper in [
        ("ratio_difference", ratios, ratio_lower, ratio_upper),
        ("absolute_difference", absolute, absolute_lower, absolute_upper),
    ]:
        measures = {
            "confirmed": point[:, -1] - point[:, 0],
            "lower": lower[:, -1] - upper[:, 0],
            "upper": upper[:, -1] - lower[:, 0],
        }
        for endpoint, values in measures.items():
            records["contrasts"].append({
                "measure": name, "endpoint": endpoint, **brr_summary(values)
            })

    # Deciles are a sensitivity check for the primary attendance rule only.
    if not imputed:
        deciles = weighted_decile_rates(students, weights, confirmed)
        for k, outcome in enumerate(OUTCOMES):
            for group in range(10):
                records["deciles"].append({
                    "outcome": outcome,
                    "decile": group + 1,
                    **brr_summary(deciles[:, group, k]),
                })
        decile_ratio = concentration_ratio(deciles)
        records["decile_contrast"].append(
            brr_summary(decile_ratio[:, -1] - decile_ratio[:, 0])
        )
    return records
