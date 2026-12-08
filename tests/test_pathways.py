"""Verify pathway classification and survey contrasts on artificial data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from college_access.data import BASE_WEIGHT, replicate_columns
from college_access.pathways import (
    DESTINATIONS, classify_destinations, contrast_records, destination_rates,
    participation_selectivity_decomposition, prepare_domain, run,
    survey_weight_matrix, weighted_rates, load_pathway_data,
)


def synthetic_students() -> pd.DataFrame:
    """Create five quintiles with known, uncertain and conflicting records."""
    responses = [
        # SES-independent patterns for exercising every classification rule.
        (0, 0, -7, -7, 5), (1, 1, 5, 2, 1), (1, 1, 3, 1, 1),
        (1, 1, 2, 1, 1), (1, 1, 1, 1, 1), (1, 1, 4, 1, 1),
        (1, 1, -9, -9, 1), (-9, 0, -7, -7, 5),
        (0, 0, 1, 1, 1), (1, 1, 1, 2, 1),
        (1, 1, -9, 3, 1), (1, 1, -9, 1, 1),
    ]
    records = []
    for quintile in range(1, 6):
        for response in responses:
            reported, imputed, selectivity, level, timing = response
            records.append({
                "STU_ID": len(records) + 1, "X1SESQ5": quintile,
                "S4EVRATNDCLG": reported, "X4EVRATNDCLG": imputed,
                "X4EVRATNDCLG_IM": int(reported == -9),
                "X4PS1SELECT": selectivity, "X4PS1LEVEL": level,
                "X4FB16ENRSTAT": timing,
            })
    students = pd.DataFrame(records)
    weights = np.linspace(1, 3, len(students))
    rng = np.random.default_rng(42)
    replicate_weights = {column: weights * rng.uniform(0.4, 1.6, len(students))
                         for column in replicate_columns(BASE_WEIGHT)}
    all_weights = pd.DataFrame({BASE_WEIGHT: weights, **replicate_weights})
    return pd.concat([students, all_weights], axis=1)


def test_classification_keeps_uncertainty_and_conflicts_separate() -> None:
    students, _ = prepare_domain(synthetic_students())
    outcomes = classify_destinations(students)
    expected = [*DESTINATIONS[:7], "participation_unresolved",
                "participation_unresolved", "enrolled_destination_unknown",
                "less_than_four_year", "unclassified_four_year"]
    assert outcomes["destination"].iloc[:12].tolist() == expected
    assert outcomes["evidence"].iloc[8] == "participation_conflict"
    assert outcomes["evidence"].iloc[9] == "level_selectivity_conflict"
    fallback = classify_destinations(students, use_imputed_participation=True)
    assert fallback["destination"].iloc[7] == "no_enrollment"
    assert fallback["used_imputation"].iloc[7]
    assert fallback["destination"].iloc[8] == "participation_unresolved"


def test_zero_weight_and_missing_ses_are_excluded() -> None:
    raw = synthetic_students()
    raw.loc[0, BASE_WEIGHT] = 0
    raw.loc[1, "X1SESQ5"] = -8
    domain, flow = prepare_domain(raw)
    assert len(domain) == 58
    assert flow["n"].tolist() == [60, 59, 58]


def test_unexpected_category_code_fails() -> None:
    raw = synthetic_students()
    raw.loc[0, "X4PS1SELECT"] = 99
    with pytest.raises(ValueError, match="Unexpected valid code"):
        prepare_domain(raw)


def test_weighted_rates_match_independent_calculation() -> None:
    weights = np.array([[1.0, 2.0, 3.0], [0.0, 4.0, 2.0]])
    indicators = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    expected = np.array([[5/6, 1/6], [1.0, 0.0]])
    np.testing.assert_allclose(weighted_rates(weights, indicators), expected)


def test_bounds_and_paired_inference() -> None:
    domain, _ = prepare_domain(synthetic_students())
    classified = domain.join(classify_destinations(domain))
    estimates, _ = destination_rates(classified)
    _, contrasts, bounds = contrast_records(estimates)
    selective_gap = estimates[5][:, 4] - estimates[1][:, 4]
    record = next(record for record in contrasts
                  if record["contrast"] == "Q5-Q1"
                  and record["destination"] == "highly_selective")
    expected_se = np.sqrt(np.mean((selective_gap[1:] - selective_gap[0]) ** 2))
    assert record["std_error"] == pytest.approx(expected_se)
    endpoints = {record["endpoint"]: record["estimate"] for record in bounds
                 if record["outcome"] == "selective"}
    assert endpoints["lower"] <= selective_gap[0] <= endpoints["upper"]
    decomposition = participation_selectivity_decomposition(estimates)
    for scenario in ("confirmed_only", "all_uncertain_enrolled_selective"):
        components = {record["component"]: record["estimate"]
                      for record in decomposition
                      if record["scenario"] == scenario
                      and record["comparison"] == "Q5-Q1"}
        assert components["total_gap"] == pytest.approx(
            components["participation_component"]
            + components["destination_component"]
        )


def test_invalid_replicate_fails() -> None:
    raw = synthetic_students()
    raw[replicate_columns(BASE_WEIGHT)[0]] = 0
    with pytest.raises(ValueError, match="weighted domain"):
        survey_weight_matrix(raw)


def test_complete_aggregate_run(tmp_path: Path) -> None:
    outputs = run(synthetic_students(), tmp_path)
    assert outputs["destination_rates"] == 80
    assert outputs["decomposition"] == 76
    assert outputs["gap_bounds"] == 8
    rates = pd.read_csv(tmp_path / "destination_rates.csv")
    sums = rates.groupby(["participation_source", "ses"])["estimate"].sum()
    np.testing.assert_allclose(sums, 1.0)
    for path in tmp_path.glob("*.csv"):
        assert "STU_ID" not in path.read_text()


def test_stata_input_roundtrip(tmp_path: Path) -> None:
    """Exercise the actual Stata column loader, not only in-memory frames."""
    input_path = tmp_path / "synthetic.dta"
    raw = synthetic_students()
    raw.to_stata(input_path, write_index=False, version=118)
    loaded = load_pathway_data(input_path)
    pd.testing.assert_frame_equal(raw, loaded, check_dtype=False)
