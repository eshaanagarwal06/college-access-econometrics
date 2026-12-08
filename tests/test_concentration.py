"""Check the gap estimands and worst-case bounds against independent calculations."""

import numpy as np
import pytest

from college_access.estimate_concentration import (
    absolute_bounds, absolute_contrast, concentration_ratio, concentration_bounds,
)


def test_ratio_and_asymmetric_bounds():
    """Check analytically derived corners for a nondegenerate rectangle."""
    lower = np.array([[[.1], [.15], [.2], [.3], [.6]]])
    upper = np.array([[[.2], [.2], [.3], [.4], [.7]]])
    assert concentration_ratio(lower)[0, 0] == pytest.approx(.6)
    low, high, min_gap, _, _ = concentration_bounds(lower, upper)
    assert low[0, 0] == pytest.approx(.2 / .5)
    assert high[0, 0] == pytest.approx(.4 / .5)
    assert min_gap[0, 0] == pytest.approx(.4)
    abs_low, abs_high = absolute_bounds(lower, upper)
    assert absolute_contrast(lower)[0, 0] == pytest.approx(.25)
    assert abs_low[0, 0] == pytest.approx(.1)
    assert abs_high[0, 0] == pytest.approx(.45)

def test_bounds_match_dense_grid_without_monotonicity():
    """A negative top increment may occur; bounds must not clip the ratio."""
    lower = np.array([[[.1], [.2], [.3], [.65], [.5]]])
    upper = np.array([[[.2], [.3], [.4], [.8], [.6]]])
    low, high, _, _, _ = concentration_bounds(lower, upper)
    grid = [(top-near)/(top-bottom)
            for top in np.linspace(.5, .6, 11)
            for near in np.linspace(.65, .8, 11)
            for bottom in np.linspace(.1, .2, 11)]
    assert low[0, 0] == pytest.approx(min(grid))
    assert high[0, 0] == pytest.approx(max(grid))
    assert high[0, 0] < 0

def test_invalid_denominator_fails():
    """Reject a possible zero denominator rather than dropping a replicate."""
    lower = np.array([[[.1], [.2], [.3], [.4], [.5]]])
    upper = lower.copy()
    upper[:, 0] = .5
    with pytest.raises(ValueError, match="denominator"):
        concentration_bounds(lower, upper)
