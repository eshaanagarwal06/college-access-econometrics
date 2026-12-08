"""Check weighted means, BRR inference and tied weighted ranks."""

import numpy as np
import pytest

from college_access.survey_statistics import brr_summary, weighted_group_rates, weighted_rank_groups


def test_survey_weighted_means():
    """Compare weighted means to a hand calculation using two weight vectors."""
    weights = np.array([[1, 3, 2, 2], [2, 2, 0, 4]])
    outcomes = np.array([[0], [1], [1], [0]])
    groups = np.array([1, 1, 2, 2])
    expected = np.array([[[0.75], [0.5]], [[0.5], [0.0]]])
    np.testing.assert_allclose(weighted_group_rates(weights, outcomes, groups, 2), expected)

def test_brr_paired_contrast():
    """Common replicate movements cancel in the difference; full center matters."""
    first = np.r_[.2, np.repeat(.3, 200)]
    second = np.r_[.6, np.repeat(.7, 200)]
    assert brr_summary(first)["std_error"] == pytest.approx(.1)
    assert brr_summary(second-first)["std_error"] == pytest.approx(0, abs=1e-15)
    with pytest.raises(ValueError):
        brr_summary(first[:-1])

def test_tied_weighted_ranks():
    """Identical SES values must stay together even with unequal weights."""
    scores = np.array([0, 1, 1, 2])
    weights = np.array([1, 3, 1, 4])
    groups = weighted_rank_groups(scores, weights, 3)
    assert groups.tolist() == [1, 2, 2, 3]
