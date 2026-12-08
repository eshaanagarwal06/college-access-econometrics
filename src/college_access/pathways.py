"""Describe post-high-school enrollment pathways through February 2016."""

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .data import BASE_WEIGHT, clean_category, replicate_columns
from .study import sha256
from .study_models import confidence_interval

FloatArray = NDArray[np.float64]
Record = dict[str, object]
FIELDS = {
    "X1SESQ5": range(1, 6),
    "S4EVRATNDCLG": (0, 1),
    "X4EVRATNDCLG": (0, 1),
    "X4EVRATNDCLG_IM": (0, 1),
    "X4PS1SELECT": range(1, 7),
    "X4PS1LEVEL": (1, 2, 3),
    "X4FB16ENRSTAT": range(1, 6),
}
DESTINATIONS = (
    "no_enrollment", "less_than_four_year", "inclusive_four_year",
    "moderately_selective", "highly_selective", "unclassified_four_year",
    "enrolled_destination_unknown", "participation_unresolved",
)
DESTINATION_INDEX = {name: index for index, name in enumerate(DESTINATIONS)}
ENROLLED = DESTINATIONS[1:-1]
UNCERTAIN_SELECTIVITY = (
    "unclassified_four_year", "enrolled_destination_unknown",
)
SELECTIVITY_DESTINATIONS = {
    1: "highly_selective", 2: "moderately_selective",
    3: "inclusive_four_year", 4: "unclassified_four_year",
    5: "less_than_four_year", 6: "less_than_four_year",
}


def load_pathway_data(path: Path) -> pd.DataFrame:
    """Load only variables needed for the 2016 survey-domain analysis."""
    columns = ["STU_ID", *FIELDS, BASE_WEIGHT,
               *replicate_columns(BASE_WEIGHT)]
    return pd.read_stata(path, columns=columns, convert_categoricals=False)


def prepare_domain(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate codes and weights; retain positive weights and observed SES."""
    if raw["STU_ID"].isna().any() or raw["STU_ID"].duplicated().any():
        raise ValueError("Student IDs must be unique and nonmissing")
    students = raw.copy()
    for field, allowed in FIELDS.items():
        students[field] = clean_category(students[field], allowed)
    full_weights = students[BASE_WEIGHT]
    positive_weight = np.isfinite(full_weights) & full_weights.gt(0)
    weighted = students.loc[positive_weight]
    domain = weighted.dropna(subset=["X1SESQ5"]).copy()
    domain["ses"] = domain["X1SESQ5"].astype(int)
    if set(domain["ses"]) != set(range(1, 6)):
        raise ValueError("All five SES quintiles must be represented")
    counts = [len(students), len(weighted), len(domain)]
    flow = pd.DataFrame({
        "stage": ["raw", "positive_weight", "known_ses"],
        "n": counts,
        "weight_sum": [np.nan, weighted[BASE_WEIGHT].sum(),
                       domain[BASE_WEIGHT].sum()],
    })
    return domain, flow


def classify_destinations(
    students: pd.DataFrame, use_imputed_participation: bool = False,
) -> pd.DataFrame:
    """Assign one exhaustive destination and an evidence label per student."""
    participation = students["S4EVRATNDCLG"].copy()
    if use_imputed_participation:
        participation = participation.fillna(students["X4EVRATNDCLG"])
    selectivity = students["X4PS1SELECT"]
    level = students["X4PS1LEVEL"]
    timing = students["X4FB16ENRSTAT"]
    expected_level = selectivity.map({1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 3})
    level_conflict = expected_level.notna() & level.notna()
    level_conflict &= expected_level.ne(level)
    enrollment_evidence = selectivity.notna() | level.notna()
    enrollment_evidence |= timing.isin([1, 2, 3, 4])
    participation_conflict = participation.eq(0) & enrollment_evidence
    participation_conflict |= participation.eq(1) & timing.eq(5)

    destination = pd.Series("participation_unresolved", index=students.index)
    evidence = pd.Series("participation_missing", index=students.index)
    evidence.loc[participation_conflict] = "participation_conflict"
    nonparticipant = participation.eq(0) & ~participation_conflict
    destination.loc[nonparticipant] = "no_enrollment"
    evidence.loc[nonparticipant] = "participation_no_enrollment"

    enrolled = participation.eq(1) & ~participation_conflict
    destination.loc[enrolled] = "enrolled_destination_unknown"
    evidence.loc[enrolled] = "destination_missing"
    evidence.loc[enrolled & level_conflict] = "level_selectivity_conflict"
    classified = enrolled & selectivity.notna() & ~level_conflict
    destination.loc[classified] = selectivity.loc[classified].map(
        SELECTIVITY_DESTINATIONS
    )
    evidence.loc[classified] = "selectivity_composite"

    # A known shorter institution cannot be a highly selective four-year one.
    level_only = enrolled & selectivity.isna() & level.notna()
    shorter = level_only & level.isin([2, 3])
    four_year = level_only & level.eq(1)
    destination.loc[shorter] = "less_than_four_year"
    destination.loc[four_year] = "unclassified_four_year"
    evidence.loc[level_only] = "institution_level_only"
    used_imputation = (
        students["S4EVRATNDCLG"].isna() & participation.notna()
    )
    return pd.DataFrame({"destination": destination, "evidence": evidence,
                         "used_imputation": used_imputation})


def survey_weight_matrix(students: pd.DataFrame) -> FloatArray:
    """Return weights of shape (201, n), full estimate first."""
    columns = [BASE_WEIGHT, *replicate_columns(BASE_WEIGHT)]
    weights = students[columns].to_numpy(dtype=float).T
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid full or replicate weights")
    if (weights[0] <= 0).any() or (weights.sum(axis=1) <= 0).any():
        raise ValueError("Empty or invalid weighted domain")
    return weights


def weighted_rates(weights: FloatArray, indicators: FloatArray) -> FloatArray:
    """Calculate (201, k) means of (n, k) indicators using aligned weights."""
    totals = weights.sum(axis=1)
    if (totals <= 0).any():
        raise ValueError("A BRR replicate has no weight in a required domain")
    return (weights @ indicators) / totals[:, None]


def summarize(estimates: FloatArray) -> dict[str, float]:
    """Summarize full and paired BRR estimates, shape (201,)."""
    if not np.isfinite(estimates).all():
        raise ValueError("Nonfinite estimate")
    point = float(estimates[0])
    standard_error = float(np.sqrt(np.mean((estimates[1:] - point) ** 2)))
    lower, upper = confidence_interval(point, standard_error)
    return {"estimate": point, "std_error": standard_error,
            "ci_low": float(lower), "ci_high": float(upper)}


def destination_rates(
    students: pd.DataFrame,
) -> tuple[dict[int, FloatArray], list[Record]]:
    """Calculate exhaustive probability vectors for every SES quintile."""
    estimates = {}
    records = []
    for quintile, group in students.groupby("ses"):
        weights = survey_weight_matrix(group)
        indicators = np.column_stack([
            group["destination"].eq(destination).to_numpy(dtype=float)
            for destination in DESTINATIONS
        ])
        rates = weighted_rates(weights, indicators)
        np.testing.assert_allclose(rates.sum(axis=1), 1.0, atol=1e-12)
        estimates[int(quintile)] = rates
        for index, destination in enumerate(DESTINATIONS):
            records.append({"ses": int(quintile), "destination": destination,
                            "domain_n": len(group),
                            "event_n": int(indicators[:, index].sum()),
                            **summarize(rates[:, index])})
    return estimates, records


def destination_probability(rates: FloatArray, destination: str) -> FloatArray:
    """Return the full and replicate estimates for a named destination."""
    return rates[:, DESTINATION_INDEX[destination]]


def sum_destinations(
    rates: FloatArray, destinations: tuple[str, ...]
) -> FloatArray:
    """Sum mutually exclusive destination probabilities across replicates."""
    indices = [DESTINATION_INDEX[name] for name in destinations]
    return rates[:, indices].sum(axis=1)


def pathway_measures(rates: FloatArray) -> dict[str, FloatArray]:
    """Calculate confirmed access and worst-case bounds on a common domain."""
    no_enrollment = destination_probability(rates, "no_enrollment")
    confirmed_selective = destination_probability(rates, "highly_selective")
    uncertain_selectivity = sum_destinations(rates, UNCERTAIN_SELECTIVITY)
    unresolved = destination_probability(rates, "participation_unresolved")
    confirmed_enrollment = sum_destinations(rates, ENROLLED)
    return {
        "participation_lower": confirmed_enrollment,
        "participation_upper": 1 - no_enrollment,
        "selective_lower": confirmed_selective,
        "selective_upper": (
            confirmed_selective + uncertain_selectivity + unresolved
        ),
        "selectivity_uncertain_enrolled": uncertain_selectivity,
        "participation_unresolved": unresolved,
    }


def contrast_records(
    estimates: dict[int, FloatArray],
) -> tuple[list[Record], list[Record], list[Record]]:
    """Calculate cohort bounds, adjacent contrasts and paired gap bounds."""
    measures = {quintile: pathway_measures(rates)
                for quintile, rates in estimates.items()}
    bounds = []
    for quintile, values in measures.items():
        for name, values_by_replicate in values.items():
            bounds.append({"ses": quintile, "measure": name,
                           **summarize(values_by_replicate)})
    contrasts = []
    for low, high in [(1, 2), (2, 3), (3, 4), (4, 5), (1, 5)]:
        for index, destination in enumerate(DESTINATIONS):
            differences = estimates[high][:, index] - estimates[low][:, index]
            contrasts.append({"contrast": f"Q{high}-Q{low}",
                              "destination": destination,
                              **summarize(differences)})
    selective = {
        quintile: destination_probability(rates, "highly_selective")
        for quintile, rates in estimates.items()
    }
    top_increment = selective[5] - selective[4]
    bottom_increment = selective[2] - selective[1]
    contrasts.append({"contrast": "(Q5-Q4)-(Q2-Q1)",
                      "destination": "highly_selective",
                      **summarize(top_increment - bottom_increment)})
    gap_bounds = []
    for outcome in ("selective", "participation"):
        lower = (
            measures[5][f"{outcome}_lower"] - measures[1][f"{outcome}_upper"]
        )
        upper = (
            measures[5][f"{outcome}_upper"] - measures[1][f"{outcome}_lower"]
        )
        for label, values in [("lower", lower), ("upper", upper)]:
            gap_bounds.append({"outcome": outcome, "endpoint": label,
                               **summarize(values)})
    return bounds, contrasts, gap_bounds


def participation_selectivity_decomposition(
    estimates: dict[int, FloatArray],
) -> list[Record]:
    """Decompose access gaps on the resolved-participation domain."""
    records = []
    for scenario in ("confirmed_only", "all_uncertain_enrolled_selective"):
        participation = {}
        selectivity = {}
        access = {}
        for quintile, rates in estimates.items():
            unresolved = destination_probability(
                rates, "participation_unresolved"
            )
            resolved = 1 - unresolved
            enrolled = sum_destinations(rates, ENROLLED)
            if (resolved <= 0).any() or (enrolled <= 0).any():
                raise ValueError("Empty resolved or enrolled BRR domain")
            selective = destination_probability(
                rates, "highly_selective"
            ).copy()
            if scenario == "all_uncertain_enrolled_selective":
                selective += sum_destinations(rates, UNCERTAIN_SELECTIVITY)
            participation[quintile] = enrolled / resolved
            selectivity[quintile] = selective / enrolled
            access[quintile] = selective / resolved
            group_measures = {
                "participation": participation[quintile],
                "conditional_selectivity": selectivity[quintile],
                "access": access[quintile],
            }
            for name, values in group_measures.items():
                records.append({
                    "scenario": scenario, "comparison": f"Q{quintile}",
                    "component": name, **summarize(values),
                })
        participation_component = (participation[5] - participation[1]) * (
            selectivity[5] + selectivity[1]) / 2
        destination_component = (selectivity[5] - selectivity[1]) * (
            participation[5] + participation[1]) / 2
        total_gap = access[5] - access[1]
        np.testing.assert_allclose(
            participation_component + destination_component, total_gap,
            atol=1e-12,
        )
        components = {
            "total_gap": total_gap,
            "participation_component": participation_component,
            "destination_component": destination_component,
            "destination_minus_participation": (
                destination_component - participation_component
            ),
        }
        for name, values in components.items():
            records.append({"scenario": scenario, "comparison": "Q5-Q1",
                            "component": name, **summarize(values)})
    return records


def evidence_audit(students: pd.DataFrame) -> list[Record]:
    """Report frequencies of evidence types and inconsistent records."""
    records = []
    for quintile, group in students.groupby("ses"):
        weights = survey_weight_matrix(group)
        indicators = {
            label: group["evidence"].eq(label)
            for label in sorted(group["evidence"].unique())
        }
        indicators["used_imputed_fallback"] = group["used_imputation"]
        for label, indicator_series in indicators.items():
            indicator = indicator_series.to_numpy(dtype=float)
            values = weighted_rates(weights, indicator[:, None])[:, 0]
            records.append({"ses": int(quintile), "evidence": label,
                            "n": int(indicator.sum()), **summarize(values)})
    return records


def run(raw: pd.DataFrame, output_directory: Path) -> dict[str, int]:
    """Write aggregate pathways tables for reported and imputed sensitivity."""
    students, flow = prepare_domain(raw)
    tables = {name: [] for name in (
        "destination_rates", "cohort_bounds", "destination_contrasts",
        "gap_bounds", "decomposition", "evidence_audit",
    )}
    participation_sources = [("reported", False), ("imputed_fallback", True)]
    for label, use_imputed in participation_sources:
        outcomes = classify_destinations(students, use_imputed)
        classified = students.join(outcomes)
        estimates, rates = destination_rates(classified)
        bounds, contrasts, gap_bounds = contrast_records(estimates)
        decomposition = participation_selectivity_decomposition(estimates)
        outputs = {
            "destination_rates": rates, "cohort_bounds": bounds,
            "destination_contrasts": contrasts, "gap_bounds": gap_bounds,
            "decomposition": decomposition,
            "evidence_audit": evidence_audit(classified),
        }
        for table_name, records in outputs.items():
            for record in records:
                tables[table_name].append(
                    {"participation_source": label, **record}
                )
    # Raw response patterns are diagnostic only and may contain small cells.
    raw_domain = raw.loc[students.index, [*FIELDS, BASE_WEIGHT]]
    patterns = raw_domain.groupby(list(FIELDS), dropna=False)[BASE_WEIGHT].agg(
        n="size", weight_sum="sum"
    ).reset_index()
    output_directory.mkdir(parents=True, exist_ok=True)
    flow.to_csv(output_directory / "sample_flow.csv", index=False)
    patterns.to_csv(
        output_directory / "response_patterns_local.csv", index=False
    )
    for name, records in tables.items():
        output_path = output_directory / f"{name}.csv"
        pd.DataFrame(records).to_csv(output_path, index=False)
    return {**{name: len(records) for name, records in tables.items()},
            "sample_flow": len(flow), "response_patterns_local": len(patterns)}


def main() -> None:
    """Run the extension in a fresh directory and record provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/pathways"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise SystemExit(f"Output directory must be empty: {args.out}")
    package_versions = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "pandas", "scipy", "patsy")
    }
    source_directory = Path(__file__).parent
    source_hashes = {
        path.name: sha256(path)
        for path in sorted(source_directory.glob("*.py"))
    }
    manifest = {
        "status": "running",
        "input_file": args.input.name,
        "input_sha256": sha256(args.input),
        "python": platform.python_version(),
        "packages": package_versions,
        "weight": BASE_WEIGHT,
        "replicates": len(replicate_columns(BASE_WEIGHT)),
        "brr_center": "full estimate",
        "code_sha256": source_hashes,
    }
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    try:
        manifest["output_rows"] = run(load_pathway_data(args.input), args.out)
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Pathway outputs: {args.out}")


if __name__ == "__main__":
    main()
