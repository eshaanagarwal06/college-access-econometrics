# Beyond College Access

**Research question:** Is the gap in highly selective first-college attendance more concentrated near the top of the socioeconomic distribution than the gap in any college attendance?

This is a descriptive economics study using the HSLS:09 2009 ninth-grade cohort, with attendance measured through February 2016. The main statistic is the difference across outcomes in `(P5 - P4) / (P5 - P1)`, where `Pq` is a survey-weighted confirmed attendance probability for SES quintile q. Classification bounds retain all uncertain observations, and all statistics use 200 matched balanced repeated replication (BRR) weights. No causal interpretation or regression controls. See [analysis plan](docs/analysis_plan.md) and [data dictionary](docs/data_dictionary.md).

## Setup and reproduce

Use Python 3.14 (validated on 3.14.10). The original raw Stata file should be at `data/raw/hsls09_16_student_pets_pear_v1_0.dta`, or supply the existing path. See [data access](data/README.md). Keep the raw file private. From the repository root:

```bash
python3.14 -m venv .venv-concentration
source .venv-concentration/bin/activate
python -m pip install -r requirements-lock.txt
python -m pytest -q

PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -m college_access.concentration \
  --input data/raw/hsls09_16_student_pets_pear_v1_0.dta \
  --out results/concentration
```

The result directory must be new or empty. Choose a new run directory instead of deleting earlier runs. The chunked Stata loader uses only required variables. Expected checks for the exact original file: 23,503 raw rows, 15,909 eligible students, 200 replicate weights, primary confirmed-outcome contrast approximately 36.60 percentage points (95% CI 28.13–45.07). Compare the complete outputs, not just the headline. The manifest fingerprints the actual input and source files. A different dataset hash or materially different estimate requires investigation.

### Optional paper figures

```bash
PYTHONPATH=src python -m college_access.concentration_reporting \
  --run results/concentration --out results/concentration/figures
```

This produces only the two main figures: socioeconomic attendance gradients and upper-end gap concentration. No duplicate table CSVs, appendix plots or website are generated. Use the original aggregate CSVs as the authoritative table inputs when drafting the manuscript.

## Outputs

| File | Use |
|---|---|
| `sample_flow.csv` | Raw, positive-weight and eligible sample counts |
| `probabilities.csv` | All quintile attendance probabilities, confirmed and possible, by participation rule |
| `concentration.csv` | Overall gap, top increment, normalized ratio, bounds and absolute contrast by outcome |
| `contrasts.csv` | Primary and absolute cross-outcome contrasts, classification endpoints and imputation sensitivity |
| `deciles.csv` | Alternative SES grouping estimates |
| `decile_contrast.csv` | Cross-outcome contrast using weighted deciles |
| `diagnostics.csv` | Minimum feasible denominators and bound-vertex diagnostics |
| `manifest.json` | Input and code hashes, versions, survey specification, output row counts, completion status |

Estimates, standard errors and interval limits in CSVs are on the probability/ratio scale. Multiply differences by 100 for percentage points; multiply ratios by 100 for percentages. Bound-endpoint confidence intervals are not the same as a confidence interval for the confirmed estimate. The absolute contrast is less robust than the normalized contrast; both are retained. See [validation memo](docs/validation.md).

## Project organization

- `src/college_access/concentration_data.py`: input validation, sample and classification.
- `src/college_access/concentration.py`: all primary and robustness estimates, BRR, manifest.
- `src/college_access/concentration_reporting.py`: optional two-figure generator.
- `tests/test_concentration.py`: numerical, classification, failure and end-to-end Stata tests.
- `docs/`: design, data dictionary, literature notes, decision log and validation.
- `data/raw/` and `results/`: local, ignored by Git; review aggregate outputs before staging them explicitly.

The earlier ridge-logit, GPA and pathway-decomposition research is superseded and retained in Git history at commit `373b29abd959875fac64e15f26c72b7240856a2e`. The local migration script creates `research/concentration` without committing or pushing, and saves the previous local results outside the repository. No raw records or pregenerated results ship with the update.

## Research status

The estimator has been rerun against the original HSLS file, with all seven CSVs exactly matching the earlier validated outputs in the analysis environment. Local macOS replication completed successfully, with all nine tests passing. The revised design is exploratory and informed by prior results, not preregistered. Outstanding checks before publication: NCES Appendix L composite construction and full survey routing, exact published NCES denominator reconciliation, disclosure review, faculty assessment of originality, and journal requirements. No manuscript is included. Do not interpret the contrast as causal or as a conventional measure of income concentration.
