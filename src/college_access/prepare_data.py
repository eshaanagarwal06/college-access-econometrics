"""Load, validate and prepare the HSLS student sample for estimation.

Inputs are the original Stata student file and its coded survey variables.
Outputs are the eligible student frame, sample flow and nested attendance
indicators. This module writes no files. See docs/data_dictionary.md.
"""

from pathlib import Path

import numpy as np
import pandas as pd

WEIGHT = "W4W1STU"
REPLICATES = 200
WEIGHT_COLUMNS = [WEIGHT] + [f"{WEIGHT}{r:03d}" for r in range(1, REPLICATES + 1)]
# Valid and missing codes come from the public-use Stata value labels.
CODES = {
    "X1SESQ5": (range(1, 6), [-8]),
    "S4EVRATNDCLG": ([0, 1], [-9, -8, -6]),
    "X4EVRATNDCLG": ([0, 1], [-8, -6]),
    "X4PS1SELECT": (range(1, 7), [-9, -8, -7, -6]),
    "X4PS1LEVEL": ([1, 2, 3], [-9, -8, -7, -6]),
    "X4FB16ENRSTAT": (range(1, 6), [-9, -8, -6]),
}
FIELDS = ["STU_ID", "X1SES", *CODES, *WEIGHT_COLUMNS]
OUTCOMES = ("any", "four_year", "moderate_or_high", "highly_selective")
DESTINATIONS = (
    "none", "shorter", "inclusive", "moderate", "highly_selective",
    "unclassified_four_year", "unknown_destination", "unresolved",
)


def load_student_data(path: Path) -> pd.DataFrame:
    """Read selected columns in chunks to limit memory on a wide Stata file."""
    with pd.read_stata(path, columns=FIELDS, convert_categoricals=False,
                       chunksize=500) as reader:
        return pd.concat(reader, ignore_index=True)


def prepare_sample(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate raw codes and weights; return eligible students and sample flow."""
    if raw["STU_ID"].isna().any() or raw["STU_ID"].duplicated().any():
        raise ValueError("Student identifiers must be unique and nonmissing")
    students = raw.copy()
    for field, (valid, missing) in CODES.items():
        values = students[field]
        if not values.dropna().isin([*valid, *missing]).all():
            raise ValueError(f"Unexpected code in {field}")
        students[field] = values.where(values.isin(valid))
    weights = students[WEIGHT_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid survey weight")
    # The longitudinal target population is represented by positive weights.
    positive = students.loc[students[WEIGHT] > 0]
    domain = positive.dropna(subset=["X1SESQ5"]).copy()
    domain["ses"] = domain["X1SESQ5"].astype(int)
    if set(domain["ses"]) != set(range(1, 6)):
        raise ValueError("All SES quintiles must be present")
    flow = pd.DataFrame({"stage": ["raw", "positive_weight", "known_ses"],
                         "n": [len(raw), len(positive), len(domain)],
                         "weight_sum": [raw[WEIGHT].sum(), positive[WEIGHT].sum(),
                                        domain[WEIGHT].sum()]})
    return domain, flow


def classify_destinations(students: pd.DataFrame, imputed: bool = False) -> pd.Series:
    """Assign one destination; unresolved information is never coded as known zero."""
    participation = students["S4EVRATNDCLG"]
    if imputed:
        participation = participation.fillna(students["X4EVRATNDCLG"])
    selectivity = students["X4PS1SELECT"]
    level = students["X4PS1LEVEL"]
    timing = students["X4FB16ENRSTAT"]
    expected_level = selectivity.map({1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 3})
    level_conflict = expected_level.notna() & level.notna() & expected_level.ne(level)
    enrollment_evidence = selectivity.notna() | level.notna() | timing.isin([1, 2, 3, 4])
    conflict = (participation.eq(0) & enrollment_evidence) | (participation.eq(1) & timing.eq(5))
    # Contradictory participation information remains unresolved.
    destination = pd.Series("unresolved", index=students.index)
    destination.loc[participation.eq(0) & ~conflict] = "none"
    enrolled = participation.eq(1) & ~conflict
    destination.loc[enrolled] = "unknown_destination"
    # A level/selectivity conflict cannot establish the institution type.
    known = enrolled & selectivity.notna() & ~level_conflict
    mapping = {1: "highly_selective", 2: "moderate", 3: "inclusive",
               4: "unclassified_four_year", 5: "shorter", 6: "shorter"}
    destination.loc[known] = selectivity.loc[known].map(mapping)
    level_only = enrolled & selectivity.isna()
    destination.loc[level_only & level.eq(1)] = "unclassified_four_year"
    destination.loc[level_only & level.isin([2, 3])] = "shorter"
    return destination


def attendance_indicators(destination: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return n-by-4 confirmed and possible binary outcomes in OUTCOMES order."""
    if not destination.isin(DESTINATIONS).all():
        raise ValueError("Unknown destination label")
    confirmed = [
        DESTINATIONS[1:-1],
        ("inclusive", "moderate", "highly_selective", "unclassified_four_year"),
        ("moderate", "highly_selective"),
        ("highly_selective",),
    ]
    uncertain = [
        ("unresolved",),
        ("unknown_destination", "unresolved"),
        ("unclassified_four_year", "unknown_destination", "unresolved"),
        ("unclassified_four_year", "unknown_destination", "unresolved"),
    ]
    lower = np.column_stack([destination.isin(labels) for labels in confirmed])
    upper = np.column_stack([destination.isin(yes + maybe)
                             for yes, maybe in zip(confirmed, uncertain)])
    return lower.astype(float), upper.astype(float)
