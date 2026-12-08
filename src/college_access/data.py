"""Load the HSLS student file and construct analysis domains."""

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

BASE_WEIGHT = "W4W1STU"
PANEL_WEIGHT = "W4W1W2W3STU"
FOLLOWUP_WEIGHT = "W4STUDENT"
SURVEY_WEIGHTS = (BASE_WEIGHT, PANEL_WEIGHT, FOLLOWUP_WEIGHT)
REPLICATE_COUNT = 200

RAW_FIELDS = [
    "STU_ID", "X1SESQ5", "X2SESQ5", "X4PS1SELECT", "S4EVRATNDCLG",
    "X1SEX", "X1RACE", "X1CONTROL", "X1LOCALE", "X1DUALLANG",
    "X1TXMTSCOR", "X1STUEDEXPCT", "X3TGPATOT",
]
VALID_CODES = {
    "X1SESQ5": range(1, 6),
    "X2SESQ5": range(1, 6),
    "X4PS1SELECT": range(1, 7),
    "S4EVRATNDCLG": (0, 1),
    "X1SEX": (1, 2),
    "X1RACE": range(1, 9),
    "X1CONTROL": (1, 2, 3),
    "X1LOCALE": range(1, 5),
    "X1DUALLANG": (1, 2, 3),
    "X1STUEDEXPCT": range(1, 12),
}
PRIMARY_COVARIATES = (
    "sex", "race", "sector", "locale", "language", "math10", "expectation",
)


def replicate_columns(weight_column: str) -> list[str]:
    """Return the 200 NCES replicate-weight names for a full weight."""
    return [
        f"{weight_column}{index:03d}"
        for index in range(1, REPLICATE_COUNT + 1)
    ]


def load_student_data(path: Path) -> pd.DataFrame:
    """Read only the survey fields and weights used by the study."""
    columns = RAW_FIELDS.copy()
    for weight_column in SURVEY_WEIGHTS:
        columns.extend([weight_column, *replicate_columns(weight_column)])
    return pd.read_stata(path, columns=columns, convert_categoricals=False)


def clean_category(values: pd.Series, allowed: Sequence[int]) -> pd.Series:
    """Set negative survey missing codes to NaN; reject unknown valid codes."""
    numeric = pd.to_numeric(values, errors="raise")
    valid = numeric.isin(allowed)
    unexpected = numeric[numeric.notna() & numeric.ge(0) & ~valid]
    if not unexpected.empty:
        codes = sorted(unexpected.unique())
        raise ValueError(f"Unexpected valid code for {values.name}: {codes}")
    return numeric.where(valid)


def prepare_student_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with cleaned survey codes and named study variables."""
    students = raw.copy()
    student_ids = students["STU_ID"]
    if student_ids.isna().any() or student_ids.duplicated().any():
        raise ValueError("Student identifiers must be unique and nonmissing")

    for column, allowed in VALID_CODES.items():
        students[column] = clean_category(students[column], allowed)

    # NCES math is already standardized; rescaling changes units, not ranks.
    math_score = pd.to_numeric(students["X1TXMTSCOR"], errors="raise")
    students["math10"] = math_score.where(math_score >= 0) / 10
    gpa = pd.to_numeric(students["X3TGPATOT"], errors="raise")
    if (gpa > 4).any():
        raise ValueError("GPA exceeds four")
    students["gpa"] = gpa.where(gpa.between(0, 4))
    students["gpa_centered"] = students["gpa"] - 3
    students["ses"] = students["X1SESQ5"]
    students["ses_later"] = students["X2SESQ5"]
    students["sex"] = students["X1SEX"]
    students["race"] = students["X1RACE"]
    students["locale"] = students["X1LOCALE"]

    # Pool categories by survey meaning rather than their outcome rates.
    students["sector"] = students["X1CONTROL"].map({1: 1, 2: 2, 3: 2})
    students["language"] = students["X1DUALLANG"].map({1: 1, 2: 2, 3: 2})
    expectation_groups = {
        1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2,
        7: 3, 8: 3, 9: 3, 10: 3, 11: 4,
    }
    students["expectation"] = students["X1STUEDEXPCT"].map(expectation_groups)

    # Unclassified four-year institutions are not known nonselective colleges.
    selectivity_codes = {1: 1, 2: 0, 3: 0, 5: 0, 6: 0}
    students["selective"] = students["X4PS1SELECT"].map(selectivity_codes)
    inclusive_codes = {**selectivity_codes, 4: 0}
    students["selective_including_unclassified"] = students["X4PS1SELECT"].map(
        inclusive_codes
    )
    students["participation"] = students["S4EVRATNDCLG"]
    return students


def positive_weight_mask(
    students: pd.DataFrame, weight_column: str
) -> pd.Series:
    """Identify students with finite, positive full-sample survey weights."""
    weights = students[weight_column]
    return np.isfinite(weights) & weights.gt(0)


def select_analysis_sample(
    students: pd.DataFrame,
    weight_column: str,
    outcome: str,
    covariates: Sequence[str] = PRIMARY_COVARIATES,
    extra_fields: Sequence[str] = (),
) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Return complete cases and selection counts for a fixed domain."""
    eligible = students.loc[positive_weight_mask(students, weight_column)]
    observed = eligible.dropna(subset=["ses", outcome])
    sample = observed.dropna(subset=[*covariates, *extra_fields]).copy()
    if sample.empty:
        raise ValueError(f"Empty sample: {weight_column}/{outcome}")
    sample_flow = [
        ("raw", len(students)),
        ("positive_weight", len(eligible)),
        ("observed_ses_and_outcome", len(observed)),
        ("complete_covariates", len(sample)),
    ]
    return sample, sample_flow
