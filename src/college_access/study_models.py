"""Weighted binary regression and NCES balanced repeated replication (BRR)."""

from typing import Sequence

import numpy as np
import pandas as pd
import patsy
from numpy.typing import NDArray
from scipy.linalg import solve
from scipy.special import expit
from scipy.stats import norm

FloatArray = NDArray[np.float64]
Scenario = tuple[str, dict[str, int | float]]


def brr_covariance(point: FloatArray, replicates: FloatArray) -> FloatArray:
    """Return (p, p) covariance from p estimates and (R, p) replicates."""
    point = np.asarray(point, dtype=float)
    replicates = np.asarray(replicates, dtype=float)
    if (
        point.ndim != 1
        or replicates.ndim != 2
        or replicates.shape[1:] != point.shape
        or len(replicates) < 2
    ):
        raise ValueError("Invalid BRR dimensions")
    if not np.isfinite(point).all() or not np.isfinite(replicates).all():
        raise ValueError("Nonfinite BRR estimate")
    # NCES uses the full-sample estimate as center, without a Fay multiplier.
    differences = replicates - point
    return differences.T @ differences / len(differences)


def validate_weights(weights: FloatArray) -> None:
    """Reject nonfinite, negative, or zero-total survey weights."""
    if (
        not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
    ):
        raise ValueError("Invalid regression weights")


def logistic_loss(
    coefficients: FloatArray,
    design: FloatArray,
    outcome: FloatArray,
    weights: FloatArray,
    penalty: FloatArray,
) -> float:
    """Evaluate the negative penalized log likelihood without log(0)."""
    linear_predictor = design @ coefficients
    negative_log_likelihood = np.sum(
        weights * np.logaddexp(0, (1 - 2 * outcome) * linear_predictor)
    )
    ridge_loss = 0.5 * np.dot(penalty * coefficients, coefficients)
    return float(negative_log_likelihood + ridge_loss)


def fit_logit(
    design: FloatArray,
    outcome: FloatArray,
    weights: FloatArray,
    start: FloatArray | None = None,
    ridge: float = 0.0,
) -> FloatArray:
    """Fit weighted logit: design (n, p), outcome/weights (n,), result (p,)."""
    design = np.asarray(design, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    weights = np.asarray(weights, dtype=float)
    validate_weights(weights)
    if not np.isfinite(design).all() or not np.isin(outcome, [0, 1]).all():
        raise ValueError("Invalid regression inputs")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("Invalid ridge penalty")
    if not np.all(design[:, 0] == 1):
        raise ValueError("Expected intercept in first design column")
    if len(np.unique(outcome[weights > 0])) != 2:
        raise ValueError("Outcome has no variation in positive-weight sample")

    # Normalize to domain n so the penalty is comparable across replicates.
    weights = weights / weights.mean()
    parameter_count = design.shape[1]
    penalty = np.full(parameter_count, ridge, dtype=float)
    penalty[0] = 0.0
    if start is None:
        coefficients = np.zeros(parameter_count)
    else:
        coefficients = np.array(start, dtype=float, copy=True)

    for _ in range(100):
        linear_predictor = design @ coefficients
        probability = expit(linear_predictor)
        residual = np.where(
            outcome == 1, expit(-linear_predictor), -probability
        )
        score = design.T @ (weights * residual) - penalty * coefficients
        curvature = weights * probability * expit(-linear_predictor)
        information = design.T @ (curvature[:, None] * design)
        information += np.diag(penalty)
        if (
            not np.isfinite(information).all()
            or np.linalg.cond(information) > 1e12
        ):
            raise RuntimeError(
                "Ill-conditioned Hessian; possible separation "
                "or rank deficiency"
            )

        direction = solve(information, score, assume_a="pos")
        converged = (
            np.max(np.abs(direction)) < 1e-8
            and np.max(np.abs(score)) / weights.sum() < 1e-8
        )
        if converged:
            if ridge == 0 and np.max(np.abs(coefficients)) > 35:
                raise RuntimeError(
                    "Possible separation: coefficient exceeds 35"
                )
            return coefficients

        old_loss = logistic_loss(
            coefficients, design, outcome, weights, penalty
        )
        step = 1.0
        # Backtracking avoids Newton steps that increase the objective.
        while step > 2**-25:
            candidate = coefficients + step * direction
            new_loss = logistic_loss(
                candidate, design, outcome, weights, penalty
            )
            if new_loss <= old_loss + 1e-9:
                break
            step *= 0.5
        if step <= 2**-25:
            raise RuntimeError("Logit line search failed")
        coefficients += step * direction

    raise RuntimeError("Logit did not converge")


def fit_lpm(
    design: FloatArray, outcome: FloatArray, weights: FloatArray
) -> FloatArray:
    """Fit weighted least squares: (n, p) design, p coefficients."""
    weights = np.asarray(weights, dtype=float)
    validate_weights(weights)
    weights = weights / weights.mean()
    information = design.T @ (weights[:, None] * design)
    if np.linalg.cond(information) > 1e12:
        raise RuntimeError("Rank deficient or ill-conditioned LPM")
    return solve(information, design.T @ (weights * outcome), assume_a="pos")


def confidence_interval(
    point: float | FloatArray, standard_error: float | FloatArray
) -> tuple[float | FloatArray, float | FloatArray]:
    """Return normal-reference, pointwise 95% interval bounds."""
    critical_value = norm.ppf(0.975)
    lower = point - critical_value * standard_error
    upper = point + critical_value * standard_error
    return lower, upper


def summarize_brr(
    point: FloatArray, replicates: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return standard errors and 95% intervals from paired replicates."""
    covariance = brr_covariance(point, replicates)
    standard_error = np.sqrt(np.maximum(np.diag(covariance), 0))
    lower, upper = confidence_interval(point, standard_error)
    return standard_error, lower, upper


def build_scenario_designs(
    students: pd.DataFrame,
    design_info: patsy.DesignInfo,
    scenarios: Sequence[Scenario],
) -> FloatArray:
    """Return (scenarios, students, coefficients) using the fitted coding."""
    designs = []
    for _, assignments in scenarios:
        scenario_students = students.assign(**assignments)
        matrices = patsy.build_design_matrices(
            [design_info], scenario_students
        )
        matrix = matrices[0]
        designs.append(np.asarray(matrix))
    return np.stack(designs)


def standardized_probabilities(
    scenario_designs: FloatArray,
    coefficients: FloatArray,
    weights: FloatArray,
    family: str,
) -> FloatArray:
    """Average predictions over students, returning one value per scenario."""
    predictions = scenario_designs @ coefficients
    if family == "logit":
        predictions = expit(predictions)
    return np.average(predictions, axis=1, weights=weights)


def fit_model(
    design: FloatArray,
    outcome: FloatArray,
    weights: FloatArray,
    family: str,
    ridge: float,
    start: FloatArray | None = None,
) -> FloatArray:
    """Dispatch to the same estimator for full and replicate weights."""
    if family == "logit":
        return fit_logit(design, outcome, weights, start=start, ridge=ridge)
    if family == "linear" and ridge == 0:
        return fit_lpm(design, outcome, weights)
    raise ValueError("Invalid estimator/penalty combination")


def fit_survey_replicates(
    design: FloatArray,
    outcome: FloatArray,
    weight_matrix: FloatArray,
    scenario_designs: FloatArray,
    formula: str,
    family: str,
    ridge: float,
) -> tuple[FloatArray, FloatArray]:
    """Return coefficients (R+1,p) and margins (R+1,s), full sample first."""
    full_coefficients = fit_model(
        design, outcome, weight_matrix[0], family, ridge
    )
    coefficients = [full_coefficients]
    margins = [standardized_probabilities(
        scenario_designs, full_coefficients, weight_matrix[0], family
    )]
    for replicate_index, weights in enumerate(weight_matrix[1:], start=1):
        try:
            fitted = fit_model(
                design, outcome, weights, family, ridge,
                start=full_coefficients
            )
            coefficients.append(fitted)
            margins.append(standardized_probabilities(
                scenario_designs, fitted, weights, family
            ))
        except Exception as exc:
            raise RuntimeError(
                f"BRR replicate {replicate_index} failed for {formula}: {exc}"
            ) from exc
    return np.asarray(coefficients), np.asarray(margins)


def coefficient_table(
    terms: Sequence[str], estimates: FloatArray, ridge: float
) -> pd.DataFrame:
    """Summarize full-sample coefficients and BRR sampling uncertainty."""
    point = estimates[0]
    standard_error, lower, upper = summarize_brr(point, estimates[1:])
    with np.errstate(divide="ignore", invalid="ignore"):
        p_values = 2 * norm.sf(np.abs(point / standard_error))
    # Penalized coefficients are not ordinary maximum-likelihood Wald tests.
    if ridge > 0:
        p_values = np.full_like(point, np.nan)
    return pd.DataFrame({
        "term": terms, "estimate": point, "std_error": standard_error,
        "ci_low": lower, "ci_high": upper, "p_normal": p_values,
    })


def margin_table(
    scenarios: Sequence[Scenario], estimates: FloatArray
) -> pd.DataFrame:
    """Report weighted scenario probabilities and their BRR uncertainty."""
    standard_error, lower, upper = summarize_brr(estimates[0], estimates[1:])
    records = [dict(scenario=label, **values) for label, values in scenarios]
    return pd.DataFrame(records).assign(
        probability=estimates[0], std_error=standard_error,
        ci_low=lower, ci_high=upper,
    )


def gap_table(
    scenarios: Sequence[Scenario], estimates: FloatArray
) -> pd.DataFrame:
    """Report Q5−Q1 probability contrasts using paired BRR differences."""
    groups = dict.fromkeys(label for label, _ in scenarios)
    records = []
    for label in groups:
        indices = {
            values["ses"]: index
            for index, (group, values) in enumerate(scenarios)
            if group == label
        }
        differences = estimates[:, indices[5]] - estimates[:, indices[1]]
        gap = differences[0]
        standard_error = np.sqrt(np.mean((differences[1:] - gap) ** 2))
        lower, upper = confidence_interval(gap, standard_error)
        records.append({
            "scenario": label, "gap_5_minus_1": gap,
            "std_error": standard_error, "ci_low": lower, "ci_high": upper,
        })
    return pd.DataFrame(records)


def estimate(
    students: pd.DataFrame,
    formula: str,
    outcome: str,
    weight_column: str,
    replicate_columns: Sequence[str],
    scenarios: Sequence[Scenario],
    family: str = "logit",
    ridge: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Fit all survey weights and return aggregate estimates and metadata."""
    design_frame = patsy.dmatrix(
        formula, students, return_type="dataframe", NA_action="raise"
    )
    design = np.asarray(design_frame, dtype=float)
    outcome_values = students[outcome].to_numpy(float)
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError(f"Rank-deficient design: {formula}")

    weight_columns = [weight_column, *replicate_columns]
    weight_matrix = students[weight_columns].to_numpy(float).T
    if (
        not np.isfinite(weight_matrix).all()
        or (weight_matrix < 0).any()
        or (weight_matrix.sum(axis=1) <= 0).any()
    ):
        raise ValueError("Invalid full or replicate weights")
    if (weight_matrix[0] <= 0).any():
        raise ValueError("Full weights must be positive in the sample")

    scenario_designs = build_scenario_designs(
        students, design_frame.design_info, scenarios
    )
    coefficients, margins = fit_survey_replicates(
        design, outcome_values, weight_matrix, scenario_designs, formula,
        family, ridge
    )
    summary = {
        "n": len(students), "weight_sum": float(weight_matrix[0].sum()),
        "replicates": len(replicate_columns), "family": family,
        "estimator": "ridge_logit" if ridge > 0 else family,
        "ridge_lambda": ridge, "rhs": formula, "outcome": outcome,
    }
    return (
        coefficient_table(design_frame.columns, coefficients, ridge),
        margin_table(scenarios, margins),
        gap_table(scenarios, margins),
        summary,
    )
