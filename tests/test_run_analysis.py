"""Exercise the complete pipeline on a deterministic synthetic Stata file."""

import numpy as np
import pandas as pd
import pytest

from college_access.prepare_data import WEIGHT_COLUMNS
from college_access.run_analysis import run_analysis


def test_end_to_end_stata_run(tmp_path):
    """Exercise loading, all 201 weights, both rules and output protection."""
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
