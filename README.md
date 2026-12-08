# Beyond College Access

Does the socioeconomic gap in first highly selective college attendance arise disproportionately between the fourth and fifth SES quintiles, compared with the gap in any postsecondary attendance?

This replication package uses the High School Longitudinal Study of 2009 (HSLS:09), baseline SES and attendance through February 2016. The analysis is descriptive: it compares survey-weighted probability gaps on a common cohort and accounts for incomplete classification. It does not identify causal effects of socioeconomic status or admissions policies.

## Reproduce the analysis

Use Python 3.14.10 and the pinned dependencies. Obtain the original Stata student file as described in [Data access](data/README.md). From the repository root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps --no-build-isolation
python -m pip check
python -m pytest -q

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -m college_access.run_analysis \
  --input data/raw/hsls09_16_student_pets_pear_v1_0.dta \
  --out results/concentration_final
```

The output directory must be empty or new. The run writes seven aggregate CSVs and a manifest recording input and source hashes, package versions and completion status. Expected checks: 23,503 raw records, 15,909 eligible students, 200 replicate weights, primary contrast 36.60 percentage points (approximate 95% CI 28.13–45.07). See [Replication](docs/replication.md) for exact output definitions and validation.

Generate the two paper figures from the completed run:

```bash
python -m college_access.make_figures \
  --run results/concentration_final \
  --out results/concentration_final/figures
```

## Code

| Module | Responsibility |
|---|---|
| `prepare_data.py` | Load and validate HSLS data, define the eligible sample, classify attendance |
| `survey_statistics.py` | Weighted group means, BRR intervals and weighted rank groups |
| `estimate_concentration.py` | Primary estimand, classification bounds and robustness checks |
| `run_analysis.py` | Run the analysis and save aggregate tables and provenance |
| `make_figures.py` | Draw the two paper figures from aggregate outputs |

Modules are in `src/college_access/`; `tests/` contains deterministic tests of the data rules, survey statistics, concentration measures and end-to-end execution.

## Documentation

- [Analysis plan](docs/analysis_plan.md): research question, estimands, inference, assumptions and interpretation.
- [Data dictionary](docs/data_dictionary.md): variables, official definitions, codes, classification and survey design.
- [Replication](docs/replication.md): expected results, output schema, verification and disclosure precautions.
- [References](docs/references.md): methodological sources and closest literature.
- [Decision log](docs/decision_log.md): scope and consequential design decisions, including exploratory status.

Raw data, detailed diagnostic outputs and private manuscript drafts remain local and are ignored by Git. Do not force-add them. The paper and any reviewed publication exhibits are separate from the replication code.
