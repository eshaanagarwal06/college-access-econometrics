"""Check sample validation, classification and nested attendance indicators."""

import numpy as np
import pandas as pd
import pytest

from college_access.prepare_data import (
    DESTINATIONS, WEIGHT_COLUMNS, classify_destinations, attendance_indicators, prepare_sample,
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
    labels = classify_destinations(students)
    assert labels.tolist() == [*DESTINATIONS, "unresolved", "unknown_destination"]
    assert classify_destinations(students, imputed=True).iloc[7] == "none"
    lower, upper = attendance_indicators(labels)
    np.testing.assert_array_equal(lower[4], [1, 1, 1, 1])
    np.testing.assert_array_equal(lower[5], [1, 1, 0, 0])
    np.testing.assert_array_equal(upper[5], [1, 1, 1, 1])
    np.testing.assert_array_equal(lower[6], [1, 0, 0, 0])
    np.testing.assert_array_equal(upper[7], [1, 1, 1, 1])
    assert np.all(lower <= upper)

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
        prepare_sample(bad)
    bad = raw.copy()
    bad.loc[0, WEIGHT_COLUMNS[0]] = -1
    with pytest.raises(ValueError, match="Invalid survey weight"):
        prepare_sample(bad)
    domain, _ = prepare_sample(raw)
    assert len(domain) == 5
