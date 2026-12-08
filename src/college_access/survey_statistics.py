"""Survey-weighted group means, balanced repeated replication and rank groups.

Inputs are arrays of student weights and binary outcomes. The first weight row
is the full-sample weight; the other 200 rows are matched replicate weights.
All estimates use the probability scale, not percentages.
"""

import numpy as np

from .prepare_data import REPLICATES


def brr_summary(values: np.ndarray) -> dict[str, float]:
    """Summarize full and 200 paired BRR estimates; normal pointwise interval."""
    if values.shape != (REPLICATES + 1,) or not np.isfinite(values).all():
        raise ValueError("Expected 201 finite estimates")
    estimate = float(values[0])
    # NCES 2018-140, equation 6-1: center on the full-weight estimate.
    standard_error = float(np.sqrt(np.mean((values[1:] - estimate) ** 2)))
    return {
        "estimate": estimate,
        "std_error": standard_error,
        "ci_low": estimate - 1.95996398454 * standard_error,
        "ci_high": estimate + 1.95996398454 * standard_error,
    }


def weighted_group_rates(
    weights: np.ndarray, outcomes: np.ndarray, groups: np.ndarray, count: int
) -> np.ndarray:
    """Return weight-by-group-by-outcome means for fixed group memberships.

    weights has shape (weight vectors, students); outcomes is (students,
    outcomes). Each group uses its own weighted denominator.
    """
    rates = []
    for group in range(1, count + 1):
        mask = groups == group
        group_weights = weights[:, mask]
        totals = group_weights.sum(axis=1)
        if (totals <= 0).any():
            raise ValueError(f"Empty weighted group {group}")
        weighted_events = group_weights @ outcomes[mask]
        rates.append(weighted_events / totals[:, None])
    return np.stack(rates, axis=1)


def weighted_rank_groups(
    scores: np.ndarray, weights: np.ndarray, count: int
) -> np.ndarray:
    """Weighted midpoint rank groups, keeping equal scores together."""
    _, inverse = np.unique(scores, return_inverse=True)
    score_weights = np.bincount(inverse, weights=weights)
    midpoint = (np.cumsum(score_weights) - score_weights / 2) / weights.sum()
    group = np.minimum(np.floor(count * midpoint).astype(int) + 1, count)
    return group[inverse]
