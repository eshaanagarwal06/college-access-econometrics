"""Deterministic tests of classification, estimands and survey calculations."""

import numpy as np
import pandas as pd
import pytest

from college_access.concentration import (
    absolute_bounds, absolute_contrast, group_rates, rank_groups, ratio,
    ratio_bounds, summarize,
)
from college_access.concentration_data import (
    DESTINATIONS, WEIGHT_COLUMNS, classify, outcome_indicators, prepare_domain,
)


def test_classification_and_nested_outcomes():
    """Missing and contradictory records retain outcome uncertainty."""
    students = pd.DataFrame({
        "S4EVRATNDCLG": [0, 1, 1, 1, 1, 1, 1, np.nan, 0, 1],
        "X4EVRATNDCLG": [0, 1, 1, 1, 1, 1, 1, 0, 0, 1],
        "X4PS1SELECT": [np.nan, 5, 3, 2, 1, 4, np.nan, np.nan, 1, 1],
        "X4PS1LEVEL": [np.nan, 2, 1, 1, 1, 1, np.nan, np.nan, 1, 2],
        "X4FB16ENRSTAT": [5, 1, 1, 1, 1, 1, 1, 5, 1, 1],
    })
    labels = classify(students)
    assert labels.tolist() == [*DESTINATIONS, "unresolved", "unknown_destination"]
    assert classify(students, imputed=True).iloc[7] == "none"
    lower, upper = outcome_indicators(labels)
    np.testing.assert_array_equal(lower[4], [1, 1, 1, 1])
    np.testing.assert_array_equal(lower[5], [1, 1, 0, 0])
    np.testing.assert_array_equal(upper[5], [1, 1, 1, 1])
    np.testing.assert_array_equal(lower[6], [1, 0, 0, 0])
    np.testing.assert_array_equal(upper[7], [1, 1, 1, 1])
    assert np.all(lower <= upper)


def test_survey_weighted_means():
    """Compare weighted means to a hand calculation using two weight vectors."""
    weights = np.array([[1, 3, 2, 2], [2, 2, 0, 4]])
    outcomes = np.array([[0], [1], [1], [0]])
    groups = np.array([1, 1, 2, 2])
    expected = np.array([[[0.75], [0.5]], [[0.5], [0.0]]])
    np.testing.assert_allclose(group_rates(weights, outcomes, groups, 2), expected)


def test_ratio_and_asymmetric_bounds():
    """Check analytically derived corners for a nondegenerate rectangle."""
    lower = np.array([[[.1], [.15], [.2], [.3], [.6]]])
    upper = np.array([[[.2], [.2], [.3], [.4], [.7]]])
    assert ratio(lower)[0, 0] == pytest.approx(.6)
    low, high, min_gap, _, _ = ratio_bounds(lower, upper)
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
    low, high, _, _, _ = ratio_bounds(lower, upper)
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
        ratio_bounds(lower, upper)


def test_brr_paired_contrast():
    """Common replicate movements cancel in the difference; full center matters."""
    first = np.r_[.2, np.repeat(.3, 200)]
    second = np.r_[.6, np.repeat(.7, 200)]
    assert summarize(first)["std_error"] == pytest.approx(.1)
    assert summarize(second-first)["std_error"] == pytest.approx(0, abs=1e-15)
    with pytest.raises(ValueError):
        summarize(first[:-1])


def test_tied_weighted_ranks():
    """Identical SES values must stay together even with unequal weights."""
    scores = np.array([0, 1, 1, 2])
    weights = np.array([1, 3, 1, 4])
    groups = rank_groups(scores, weights, 3)
    assert groups.tolist() == [1, 2, 2, 3]


def test_bad_raw_code_and_weight_rejected():
    """Validate even weights for records that would be excluded."""
    raw = pd.DataFrame({"STU_ID": range(5), "X1SESQ5": range(1, 6),
                        "X1SES": range(5), "S4EVRATNDCLG": 1,
                        "X4EVRATNDCLG": 1, "X4PS1SELECT": 1,
                        "X4PS1LEVEL": 1, "X4FB16ENRSTAT": 1})
    raw = pd.concat([raw, pd.DataFrame(1., index=raw.index,
                                      columns=WEIGHT_COLUMNS)], axis=1)
    bad = raw.copy()
    bad.loc[0, "X4PS1SELECT"] = -99
    with pytest.raises(ValueError, match="Unexpected code"):
        prepare_domain(bad)
    bad = raw.copy()
    bad.loc[0, WEIGHT_COLUMNS[0]] = -1
    with pytest.raises(ValueError, match="Invalid survey weight"):
        prepare_domain(bad)
    domain, _ = prepare_domain(raw)
    assert len(domain) == 5


def test_end_to_end_stata_run(tmp_path):
    """Exercise loading, all 201 weights, both rules and output protection."""
    from college_access.concentration import run_analysis

    records = []
    for decile in range(1, 11):
        # Every outcome rises by one person per decile (20 students each).
        # Thus each adjacent quintile increment is exactly 1/4 of its gap.
        selectivity_codes = [1] * (decile - 1) + [2, 3, 5]
        selectivity_codes += [-7] * (20 - len(selectivity_codes))
        for selectivity in selectivity_codes:
            attended = int(selectivity != -7)
            level = {1: 1, 2: 1, 3: 1, 5: 2, -7: -7}[selectivity]
            records.append({
                "STU_ID": len(records) + 1,
                "X1SESQ5": (decile - 1) // 2 + 1,
                "X1SES": float(decile),
                "S4EVRATNDCLG": attended,
                "X4EVRATNDCLG": attended,
                "X4PS1SELECT": selectivity,
                "X4PS1LEVEL": level,
                "X4FB16ENRSTAT": 1 if attended else 5,
            })
    students = pd.DataFrame(records)
    weights = pd.DataFrame(1.0, index=students.index, columns=WEIGHT_COLUMNS)
    raw = pd.concat([students, weights], axis=1)
    input_path = tmp_path / "synthetic.dta"
    raw.to_stata(input_path, write_index=False, version=118)
    output = tmp_path / "results"
    manifest = run_analysis(input_path, output)
    assert manifest["status"] == "complete"
    assert manifest["replicates"] == 200
    assert manifest["output_rows"] == {
        "probabilities": 80, "concentration": 48, "contrasts": 12,
        "diagnostics": 8, "deciles": 40, "decile_contrast": 1, "sample_flow": 3,
    }
    ratios = pd.read_csv(output / "concentration.csv").query("measure == 'ratio'")
    np.testing.assert_allclose(ratios.estimate, 0.25)
    contrasts = pd.read_csv(output / "contrasts.csv")
    np.testing.assert_allclose(contrasts.estimate, 0, atol=1e-12)
    for path in output.glob("*.csv"):
        assert "STU_ID" not in path.read_text()
    with pytest.raises(ValueError, match="must be empty"):
        run_analysis(input_path, output)
