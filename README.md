# Socioeconomic Inequality and Access to Selective Higher Education

An observational study of educational opportunity using public-use data from the NCES High School Longitudinal Study of 2009 (HSLS:09).

## Research question

How does ninth-grade socioeconomic status relate to enrollment at highly selective four-year colleges among students with observed postsecondary destinations? How do these disparities vary after accounting for demographics, school environment and academic preparation? College participation is analyzed separately.

The study estimates weighted probabilities and contrasts using categorical SES, ridge logistic regression, a linear probability model and 200 survey replicate weights. The [analysis plan](docs/analysis_plan.md) defines the outcomes, estimands, specifications and limitations. The analysis is descriptive and observational, not a causal estimate of admissions or the effect of SES.

## Reproduce the study

1. Download the official NCES dataset following [data access instructions](data/README.md). Only the student file is required.
2. Create a Python 3.10+ environment (for exact versions, see `requirements-lock.txt` when present and the published results manifest).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e '.[dev]'
python -m pytest -q
```

If reproducing without a lockfile, use `python -m pip install -e '.[dev]'` instead of the two installation commands. On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell.

3. Run the study in a new or empty output directory. Use a different directory if `results/current` already contains outputs.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python -m college_access.study \
  --input data/raw/hsls09_16_student_pets_pear_v1_0.dta \
  --out results/current
```

The program executes 14 specifications and 200 BRR replicate fits per model, and fails visibly if a fit fails. Only aggregate tables are written. The manifest records input and source-code hashes, package versions, settings and completion status.

## Repository structure

```text
src/college_access/
    data.py           # load survey fields, recode, select samples
    study_models.py   # weighted estimators, BRR, probability contrasts
    study.py          # conditional selectivity models and execution
    pathways.py       # cohort-wide destinations, bounds and decomposition
tests/               # numerical and synthetic-data tests
docs/analysis_plan.md
data/README.md
```

## Outputs

| File | Contents |
|---|---|
| `manifest.json` | Input/code hashes, package versions and execution status |
| `sample_flow.csv` | Sequential eligibility and complete-case counts |
| `missingness.csv` | Detailed local diagnostics by SES |
| `observed_rates.csv` | Weighted participation and destination rates |
| `coefficients.csv` | Model coefficient estimates and BRR uncertainty |
| `model_summary.csv` | Specifications, sample sizes and survey weights |
| `predictive_margins.csv` | Standardized probabilities |
| `ses_gaps.csv` | Paired highest-minus-lowest SES probability contrasts |
| `gpa_support.csv` | Sample support for GPA scenarios |

Keep all student-level data local. Publish only reviewed aggregate outputs; detailed missingness tables may contain very small cells. Survey weights do not eliminate item nonresponse or conditional selection. Report pointwise confidence intervals and avoid causal interpretations of coefficient or probability changes across models.

## Cohort-wide pathways through February 2016

Estimate mutually exclusive post-high-school destinations for the positive-weight
baseline-to-second-follow-up domain with known baseline SES. Retain unresolved
participation and unknown institution selectivity as separate categories. This
module also calculates partial-identification bounds and decomposes confirmed
access disparities into participation and destination components on the domain
with resolved participation. All contrasts use paired BRR estimates.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python -m college_access.pathways \
  --input data/raw/hsls09_16_student_pets_pear_v1_0.dta \
  --out results/pathways
```

See the [pathways methodology](docs/analysis_plan.md#cohort-wide-pathways-through-february-2016).
Outputs include `destination_rates.csv`, `cohort_bounds.csv`,
`destination_contrasts.csv`, `gap_bounds.csv`, `decomposition.csv`,
`sample_flow.csv` and `manifest.json`. `evidence_audit.csv` and
`response_patterns_local.csv` are local diagnostics, not publication tables.
Review all outputs for sparse cells before publishing.
