"""Run the standalone HSLS study and write aggregate research outputs."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .data import (
    BASE_WEIGHT, FOLLOWUP_WEIGHT, PANEL_WEIGHT, PRIMARY_COVARIATES,
    REPLICATE_COUNT, load_student_data, positive_weight_mask,
    prepare_student_data, replicate_columns, select_analysis_sample,
)
from .study_models import Scenario, confidence_interval, estimate

RIDGE = 0.16
RIDGE_SENSITIVITY = (0.04, 0.64)
GPA_GRID = (2.5, 3.0, 3.5, 4.0)
SES_FORMULA = "C(ses, Treatment(reference=1))"
DEMOGRAPHIC_FORMULA = (
    "C(sex, Treatment(reference=1)) + C(race, Treatment(reference=8))"
    " + C(language, Treatment(reference=1))"
)
SCHOOL_FORMULA = (
    "C(sector, Treatment(reference=1)) + C(locale, Treatment(reference=1))"
)
ACADEMIC_FORMULA = "math10 + C(expectation, Treatment(reference=2))"
DEMOGRAPHIC_MODEL = f"{SES_FORMULA} + {DEMOGRAPHIC_FORMULA}"
SCHOOL_MODEL = f"{DEMOGRAPHIC_MODEL} + {SCHOOL_FORMULA}"
FULL_MODEL = f"{SCHOOL_MODEL} + {ACADEMIC_FORMULA}"
PRIMARY_MODELS = (
    ("M1_SES", SES_FORMULA),
    ("M2_demographics", DEMOGRAPHIC_MODEL),
    ("M3_school", SCHOOL_MODEL),
    ("M4_preparation", FULL_MODEL),
)
OUTPUT_TABLES = (
    "coefficients", "predictive_margins", "ses_gaps", "model_summary",
    "sample_flow", "observed_rates", "missingness", "gpa_support",
)
Records = list[dict[str, object]]
Results = dict[str, Records]


def prediction_scenarios(
    gpa_values: Sequence[float] | None = None
) -> list[Scenario]:
    """Construct SES quintile scenarios, optionally at each specified GPA."""
    if gpa_values is None:
        return [("overall", {"ses": quintile}) for quintile in range(1, 6)]
    scenarios = []
    for gpa in gpa_values:
        for quintile in range(1, 6):
            scenarios.append((f"GPA {gpa:.1f}", {
                "ses": quintile, "gpa_centered": gpa - 3,
            }))
    return scenarios


def observed_rates(
    students: pd.DataFrame, weight_column: str, outcome: str, label: str
) -> Records:
    """Calculate direct weighted outcome rates by SES with BRR intervals."""
    records = []
    columns = [weight_column, *replicate_columns(weight_column)]
    for quintile, group in students.groupby("ses"):
        weights = group[columns].to_numpy(float).T
        outcome_values = group[outcome].to_numpy(float)
        if (
            not np.isfinite(weights).all()
            or (weights < 0).any()
            or (weights.sum(axis=1) <= 0).any()
        ):
            raise ValueError("Invalid rate weights")
        probabilities = (weights @ outcome_values) / weights.sum(axis=1)
        point = probabilities[0]
        standard_error = np.sqrt(np.mean((probabilities[1:] - point) ** 2))
        lower, upper = confidence_interval(point, standard_error)
        records.append({
            "analysis": label, "ses": int(quintile), "n": len(group),
            "probability": point, "std_error": standard_error,
            "ci_low": lower, "ci_high": upper,
        })
    return records


def gpa_support(students: pd.DataFrame) -> Records:
    """Count observations within 0.25 GPA points of each scenario."""
    records = []
    for quintile, group in students.groupby("ses"):
        for gpa in GPA_GRID:
            nearby = group.loc[group["gpa"].between(gpa - 0.25, gpa + 0.25)]
            records.append({
                "ses": int(quintile), "gpa": gpa, "n": len(nearby),
                "weight_sum": nearby[PANEL_WEIGHT].sum(),
            })
    return records


def missingness_by_ses(students: pd.DataFrame) -> Records:
    """Describe missing or excluded fields within the baseline domain."""
    eligible = students.loc[
        positive_weight_mask(students, BASE_WEIGHT) & students["ses"].notna()
    ]
    fields = [
        "X4PS1SELECT", "selective", "participation", *PRIMARY_COVARIATES,
        "gpa", "ses_later",
    ]
    records = []
    for quintile, group in eligible.groupby("ses"):
        for field in fields:
            missing = group[field].isna()
            missing_rate = np.average(missing, weights=group[BASE_WEIGHT])
            records.append({
                "ses": int(quintile), "variable": field, "n": len(group),
                "missing_n": int(missing.sum()),
                "weighted_missing_rate": missing_rate,
            })
    return records


def record_sample(
    results: Results,
    students: pd.DataFrame,
    label: str,
    weight_column: str,
    outcome: str,
    covariates: Sequence[str] = PRIMARY_COVARIATES,
    extra_fields: Sequence[str] = (),
) -> pd.DataFrame:
    """Select a study domain and append its sample-flow records."""
    sample, flow = select_analysis_sample(
        students, weight_column, outcome, covariates, extra_fields
    )
    for stage, count in flow:
        results["sample_flow"].append({
            "analysis": label, "weight": weight_column,
            "stage": stage, "n": count,
        })
    return sample


def record_model(
    results: Results,
    name: str,
    sample: pd.DataFrame,
    formula: str,
    weight_column: str,
    outcome: str = "selective",
    family: str = "logit",
    gpa_values: Sequence[float] | None = None,
    ridge: float | None = None,
) -> None:
    """Estimate one specification and append its aggregate output tables."""
    if ridge is None:
        ridge = RIDGE if family == "logit" else 0.0
    print(
        f"Estimating {name} ({len(sample):,} observations, "
        f"{REPLICATE_COUNT} BRR replicates, lambda={ridge:g})",
        flush=True,
    )
    coefficients, margins, gaps, summary = estimate(
        sample, formula, outcome, weight_column,
        replicate_columns(weight_column),
        prediction_scenarios(gpa_values), family, ridge=ridge,
    )
    model_tables = {
        "coefficients": coefficients,
        "predictive_margins": margins,
        "ses_gaps": gaps,
    }
    for table_name, table in model_tables.items():
        labeled_table = table.assign(model=name, weight=weight_column)
        records = labeled_table.to_dict("records")
        results[table_name].extend(records)
    results["model_summary"].append(
        dict(model=name, weight=weight_column, **summary)
    )


def run_primary_models(
    results: Results, students: pd.DataFrame
) -> pd.DataFrame:
    """Fit nested primary models and same-sample estimator sensitivities."""
    primary = record_sample(
        results, students, "primary", BASE_WEIGHT, "selective"
    )
    for name, formula in PRIMARY_MODELS:
        record_model(results, name, primary, formula, BASE_WEIGHT)
    record_model(
        results, "S1_LPM", primary, FULL_MODEL, BASE_WEIGHT, family="linear"
    )
    for penalty in RIDGE_SENSITIVITY:
        record_model(
            results, f"S5_ridge_{penalty:g}", primary, FULL_MODEL, BASE_WEIGHT,
            ridge=penalty,
        )
    return primary


def run_sensitivity_models(
    results: Results, students: pd.DataFrame, primary: pd.DataFrame
) -> None:
    """Check alternate outcome definitions and common-sample weights."""
    inclusive = record_sample(
        results, students, "unclassified_included", BASE_WEIGHT,
        "selective_including_unclassified",
    )
    record_model(
        results, "S2_unclassified_included", inclusive, FULL_MODEL,
        BASE_WEIGHT,
        outcome="selective_including_unclassified",
    )
    common = primary.loc[positive_weight_mask(primary, FOLLOWUP_WEIGHT)].copy()
    record_model(
        results, "S3_common_BASE_weight", common, FULL_MODEL, BASE_WEIGHT
    )
    record_model(
        results, "S4_common_F2_weight", common, FULL_MODEL, FOLLOWUP_WEIGHT
    )


def run_gpa_models(results: Results, students: pd.DataFrame) -> None:
    """Fit exploratory GPA and later-SES models on a fixed sample."""
    # The panel weight adjusts survey response, not transcript response.
    sample = record_sample(
        results, students, "GPA_and_later_SES", PANEL_WEIGHT, "selective",
        extra_fields=("gpa", "ses_later"),
    )
    gpa_formula = FULL_MODEL + " + gpa_centered"
    interaction = FULL_MODEL.replace(
        SES_FORMULA, SES_FORMULA + " * gpa_centered", 1
    )
    record_model(
        results, "E1_GPA_sample_baseline", sample, FULL_MODEL, PANEL_WEIGHT
    )
    record_model(results, "E2_GPA_adjusted", sample, gpa_formula, PANEL_WEIGHT)
    record_model(
        results, "E3_GPA_interaction", sample, interaction, PANEL_WEIGHT,
        gpa_values=GPA_GRID,
    )
    later_ses = sample.assign(ses=sample["ses_later"])
    record_model(results, "E4_later_SES", later_ses, gpa_formula, PANEL_WEIGHT)
    results["gpa_support"].extend(gpa_support(sample))


def run_descriptive_analysis(
    results: Results, students: pd.DataFrame, primary: pd.DataFrame
) -> None:
    """Report participation separately from destination selectivity."""
    participation = record_sample(
        results, students, "participation", BASE_WEIGHT, "participation",
        covariates=(),
    )
    observed = record_sample(
        results, students, "selectivity_observed", BASE_WEIGHT, "selective",
        covariates=(),
    )
    results["observed_rates"].extend(observed_rates(
        participation, BASE_WEIGHT, "participation", "ever_attended_by_Feb2016"
    ))
    results["observed_rates"].extend(observed_rates(
        observed, BASE_WEIGHT, "selective", "classified_first_destination"
    ))
    results["observed_rates"].extend(observed_rates(
        primary, BASE_WEIGHT, "selective", "primary_complete_case"
    ))
    results["missingness"].extend(missingness_by_ses(students))


def run(raw: pd.DataFrame, output_directory: Path) -> dict[str, int]:
    """Execute all specifications and save aggregate tables and row counts."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    students = prepare_student_data(raw)
    results: Results = {name: [] for name in OUTPUT_TABLES}
    primary = run_primary_models(results, students)
    run_sensitivity_models(results, students, primary)
    run_gpa_models(results, students)
    run_descriptive_analysis(results, students, primary)
    for name, records in results.items():
        output_path = output_directory / f"{name}.csv"
        pd.DataFrame(records).to_csv(output_path, index=False)
    return {name: len(records) for name, records in results.items()}


def sha256(path: Path) -> str:
    """Fingerprint a file without loading it entirely into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(input_path: Path) -> dict[str, object]:
    """Record input and code hashes, versions and statistical settings."""
    source_directory = Path(__file__).parent
    package_versions = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "pandas", "scipy", "patsy")
    }
    code_hashes = {
        path.name: sha256(path)
        for path in sorted(source_directory.glob("*.py"))
    }
    return {
        "status": "running", "input_file": input_path.name,
        "input_sha256": sha256(input_path),
        "python": platform.python_version(),
        "packages": package_versions,
        "brr": {"replicates": REPLICATE_COUNT, "scale": 1 / REPLICATE_COUNT,
                "center": "full estimate"},
        "ridge": {"lambda": RIDGE, "sensitivity": list(RIDGE_SENSITIVITY),
                  "weight_normalization": "sum equals fixed domain n",
                  "intercept_penalized": False},
        "code_sha256": code_hashes,
    }


def main() -> None:
    """Run the command-line study and record its status in the manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/current"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # A fresh directory prevents stale outputs from mixing with current ones.
    if any(args.out.iterdir()):
        raise SystemExit(f"Output directory must be empty: {args.out}")
    metadata = build_manifest(args.input)
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(metadata, indent=2) + "\n")
    try:
        metadata["output_rows"] = run(load_student_data(args.input), args.out)
        metadata["status"] = "complete"
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = str(exc)
        raise
    finally:
        manifest_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Study outputs: {args.out}")


if __name__ == "__main__":
    main()
