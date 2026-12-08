"""Verify survey estimation and data preparation using synthetic data only."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.special import expit

from college_access.data import (
    SURVEY_WEIGHTS, prepare_student_data, replicate_columns,
)
from college_access.study import prediction_scenarios, run
from college_access.study_models import brr_covariance, estimate, fit_logit


def synthetic_students(count: int = 800) -> pd.DataFrame:
    """Return artificial student data and 200 weights per weight family."""
    random = np.random.default_rng(42)
    students = pd.DataFrame({
        "STU_ID": np.arange(count),
        "X1SESQ5": random.integers(1, 6, count),
        "X2SESQ5": random.integers(1, 6, count),
        "X4PS1SELECT": random.integers(1, 7, count),
        "S4EVRATNDCLG": random.integers(0, 2, count),
        "X1SEX": random.integers(1, 3, count),
        "X1RACE": random.integers(1, 9, count),
        "X1CONTROL": random.integers(1, 4, count),
        "X1LOCALE": random.integers(1, 5, count),
        "X1DUALLANG": random.integers(1, 4, count),
        "X1TXMTSCOR": random.normal(50, 7, count),
        "X1STUEDEXPCT": random.integers(1, 12, count),
        "X3TGPATOT": random.uniform(1, 4, count),
    })
    weights = {}
    for full_weight in SURVEY_WEIGHTS:
        weights[full_weight] = random.uniform(1, 3, count)
        for replicate in replicate_columns(full_weight):
            multiplier = random.uniform(0.5, 1.5, count)
            weights[replicate] = weights[full_weight] * multiplier
    return pd.concat([students, pd.DataFrame(weights)], axis=1)


def test_brr_full_estimate_centering() -> None:
    point = np.array([2.0, 3.0])
    replicates = np.array([[1.0, 5.0], [4.0, 3.0]])
    expected = [[2.5, -1], [-1, 2]]
    np.testing.assert_allclose(brr_covariance(point, replicates), expected)


def test_logit_matches_statsmodels_and_weight_scaling() -> None:
    random = np.random.default_rng(88)
    design = np.column_stack([np.ones(900), random.normal(size=900)])
    outcome = random.binomial(1, expit(design @ [-0.3, 0.7]))
    weights = random.uniform(0.5, 3, len(outcome))
    fitted = fit_logit(design, outcome, weights)
    reference = sm.GLM(
        outcome, design, family=sm.families.Binomial(), freq_weights=weights
    ).fit().params
    np.testing.assert_allclose(fitted, reference, atol=1e-7)
    rescaled = fit_logit(design, outcome, 100 * weights)
    np.testing.assert_allclose(fitted, rescaled, atol=1e-10)


def test_categorical_margins_and_gap_match_direct_rates() -> None:
    students = pd.DataFrame({
        "ses": np.repeat(np.arange(1, 6), 8),
        "outcome": np.tile([0, 1, 1, 0, 0, 1, 0, 1], 5),
        "full_weight": np.arange(1, 41),
    })
    students["replicate_1"] = students["full_weight"] * np.tile([1, 2], 20)
    students["replicate_2"] = students["full_weight"] * np.tile([2, 1], 20)
    _, margins, gaps, _ = estimate(
        students, "C(ses)", "outcome", "full_weight",
        ["replicate_1", "replicate_2"], prediction_scenarios()
    )
    direct_rates = []
    for weight_column in ("full_weight", "replicate_1", "replicate_2"):
        rates = []
        for _, group in students.groupby("ses"):
            rate = np.average(group["outcome"], weights=group[weight_column])
            rates.append(rate)
        direct_rates.append(rates)
    direct = np.array(direct_rates)
    expected_se = np.sqrt(np.mean((direct[1:] - direct[0]) ** 2, axis=0))
    np.testing.assert_allclose(margins.probability, direct[0], atol=1e-8)
    np.testing.assert_allclose(margins.std_error, expected_se, atol=1e-8)
    direct_gaps = direct[:, -1] - direct[:, 0]
    gap_se = np.sqrt(np.mean((direct_gaps[1:] - direct_gaps[0]) ** 2))
    assert gaps.std_error.iloc[0] == pytest.approx(gap_se, abs=1e-8)


def test_outcome_coding_and_missing_values() -> None:
    students = synthetic_students(6)
    students["X4PS1SELECT"] = [1, 2, 4, 5, -7, -9]
    students["S4EVRATNDCLG"] = [1, 1, 1, 1, 0, -8]
    students.loc[0, "X3TGPATOT"] = -1
    prepared = prepare_student_data(students)
    assert prepared.selective.iloc[0] == 1
    assert prepared.selective.iloc[1] == 0
    assert pd.isna(prepared.selective.iloc[2])
    assert prepared.selective.iloc[3] == 0
    assert prepared.selective_including_unclassified.iloc[2] == 0
    assert pd.isna(prepared.selective.iloc[4])
    assert prepared.participation.iloc[4] == 0
    assert pd.isna(prepared.gpa.iloc[0])


def test_failed_replicate_is_not_silently_dropped() -> None:
    students = pd.DataFrame({
        "ses": np.repeat(np.arange(1, 6), 4),
        "outcome": np.tile([0, 1, 0, 1], 5),
        "full_weight": 1.0, "replicate_1": 1.0, "replicate_2": 0.0,
    })
    with pytest.raises(ValueError, match="weights"):
        estimate(
            students, "C(ses)", "outcome", "full_weight",
            ["replicate_1", "replicate_2"],
            prediction_scenarios(),
        )


def test_end_to_end_synthetic(tmp_path: Path) -> None:
    outputs = run(synthetic_students(), tmp_path)
    assert outputs["model_summary"] == 14
    summary = pd.read_csv(tmp_path / "model_summary.csv")
    assert (summary.replicates == 200).all()
    assert summary.iloc[:4].n.nunique() == 1
    assert outputs["gpa_support"] == 20


def test_ridge_separation_and_weight_scaling() -> None:
    design = np.column_stack([np.ones(12), np.repeat([0.0, 1.0], 6)])
    outcome = np.array([0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1.0])
    weights = np.ones(12)
    weights[-1] = 0
    fitted = fit_logit(design, outcome, weights, ridge=0.16)
    assert np.isfinite(fitted).all()
    assert fitted[1] < 0
    np.testing.assert_allclose(
        fitted, fit_logit(design, outcome, weights * 200, ridge=0.16),
        atol=1e-9
    )
    normalized_weights = weights / weights.mean()

    def independent_objective(coefficients: np.ndarray) -> float:
        """Evaluate the same ridge objective for an independent optimizer."""
        linear_predictor = design @ coefficients
        log_loss = np.logaddexp(0, (1 - 2 * outcome) * linear_predictor)
        loss = np.sum(normalized_weights * log_loss)
        return float(loss + 0.08 * coefficients[1] ** 2)

    reference = minimize(
        independent_objective, np.zeros(2), method="BFGS", tol=1e-8
    )
    np.testing.assert_allclose(fitted, reference.x, atol=2e-6)


def test_ridge_brr_retains_separated_and_absent_category() -> None:
    students = pd.DataFrame({
        "ses": np.repeat(np.arange(1, 6), 12),
        "rare": np.tile([0] * 10 + [1, 1], 5),
        "outcome": np.tile([0, 1] * 6, 5), "full_weight": 1.0,
    })
    rare_event = (students.rare == 1) & (students.outcome == 1)
    students["replicate_1"] = np.where(rare_event, 0.0, 1.0)
    students["replicate_2"] = np.where(students.rare == 1, 0.0, 1.0)
    coefficients, margins, _, summary = estimate(
        students, "C(ses)+C(rare)", "outcome", "full_weight",
        ["replicate_1", "replicate_2"],
        prediction_scenarios(), ridge=0.16,
    )
    assert summary["replicates"] == 2
    assert summary["n"] == 60
    assert summary["ridge_lambda"] == 0.16
    assert np.isfinite(margins[["probability", "std_error"]]).all().all()
    assert np.isfinite(coefficients.estimate).all()
    assert coefficients.p_normal.isna().all()


def test_invalid_category_is_not_silently_recoded() -> None:
    students = synthetic_students(6)
    students.loc[0, "X1RACE"] = 99
    with pytest.raises(ValueError, match="X1RACE"):
        prepare_student_data(students)


def test_duplicate_student_ids_are_rejected() -> None:
    students = synthetic_students(6)
    students.loc[0, "STU_ID"] = students.loc[1, "STU_ID"]
    with pytest.raises(ValueError, match="unique"):
        prepare_student_data(students)


def test_manifest_covers_current_source_files(tmp_path: Path) -> None:
    from college_access import study
    from college_access.study import build_manifest, sha256

    input_path = tmp_path / "artificial_input.dta"
    input_path.write_bytes(b"synthetic test input")
    manifest = build_manifest(input_path)
    assert manifest["input_sha256"] == sha256(input_path)
    source_directory = Path(study.__file__).parent
    expected_hashes = {
        path.name: sha256(path)
        for path in source_directory.glob("*.py")
    }
    assert manifest["code_sha256"] == expected_hashes
    assert manifest["brr"]["replicates"] == 200
