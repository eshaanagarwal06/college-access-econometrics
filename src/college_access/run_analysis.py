"""Run the complete analysis on a local Stata file and save aggregate results.

Usage: python -m college_access.run_analysis --input FILE --out DIRECTORY.
The output directory must be empty. No student-level data are exported.
"""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .estimate_concentration import estimate_attendance_gaps
from .prepare_data import REPLICATES, WEIGHT, load_student_data, prepare_sample


def sha256(path: Path) -> str:
    """Hash a file in chunks without reading it entirely into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_analysis(input_path: Path, output_directory: Path) -> dict:
    """Load a Stata file and write aggregate CSVs and a provenance manifest.

    The output directory must be empty. Return the completed manifest.
    Any estimation failure is recorded and raised, not silently ignored.
    """
    output_directory.mkdir(parents=True, exist_ok=True)
    if any(output_directory.iterdir()):
        raise ValueError("Output directory must be empty")

    source_directory = Path(__file__).parent
    manifest = {
        "status": "running",
        "input": input_path.name,
        "input_sha256": sha256(input_path),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "pandas")},
        "weight": WEIGHT,
        "replicates": REPLICATES,
        "brr_scale": 1 / REPLICATES,
        "brr_center": "full estimate",
        "code_sha256": {
            path.name: sha256(path) for path in sorted(source_directory.glob("*.py"))
        },
    }
    manifest_path = output_directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    try:
        print("Loading and validating HSLS student data...", flush=True)
        students, flow = prepare_sample(load_student_data(input_path))
        flow.to_csv(output_directory / "sample_flow.csv", index=False)
        tables = {}
        participation_rules = [("reported", False), ("imputed_fallback", True)]
        for label, imputed in participation_rules:
            print(f"Estimating {label} with {REPLICATES} replicates...", flush=True)
            estimates = estimate_attendance_gaps(students, imputed)
            for name, records in estimates.items():
                for record in records:
                    tables.setdefault(name, []).append({
                        "participation_source": label, **record,
                    })
        for name, rows in tables.items():
            pd.DataFrame(rows).to_csv(output_directory / f"{name}.csv", index=False)
        manifest["output_rows"] = {name: len(rows) for name, rows in tables.items()}
        manifest["output_rows"]["sample_flow"] = len(flow)
        manifest["status"] = "complete"
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = str(error)
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    contrasts = pd.DataFrame(tables["contrasts"])
    main = contrasts.loc[
        contrasts["participation_source"].eq("reported")
        & contrasts["measure"].eq("ratio_difference")
        & contrasts["endpoint"].eq("confirmed")
    ].iloc[0]
    print(f"Eligible students: {len(students):,}")
    print(f"Primary contrast: {100 * main.estimate:.2f} percentage points")
    print(f"95% CI: [{100 * main.ci_low:.2f}, {100 * main.ci_high:.2f}] pp")
    print(f"Aggregate outputs: {output_directory}")
    return manifest


def main() -> None:
    """Parse command-line paths and run the empirical analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run_analysis(args.input, args.out)


if __name__ == "__main__":
    main()
