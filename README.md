# Socioeconomic Inequality and Access to Selective Higher Education

An observational study of college enrollment destinations and educational opportunity using the NCES High School Longitudinal Study of 2009 (HSLS:09). All analysis uses Python and public-use survey data. Empirical results are pending validation.

## Research questions

How does ninth-grade socioeconomic status relate to highly selective four-year college enrollment among students with observed postsecondary destinations? How do these disparities vary with educational preparation and school context? How sensitive are the estimates to alternative survey weights, definitions of selectivity, and socioeconomic measurement?

See [analysis plan](docs/analysis_plan.md) for the estimands, outcome definitions, covariate groups, inference, limitations, and planned extensions. The analysis is observational, not a causal estimate of admissions or the impact of socioeconomic status.

## Reproduce

Use Python 3.10+ and the official NCES public-use 2009–16 PETS/PEAR v1.0 student file (see [data instructions](data/README.md)). Do not commit any student-level files.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest tests/test_study.py -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python -m college_access.study \
  --input data/raw/hsls09_16_student_pets_pear_v1_0.dta \
  --out results/study_v031
```

The output directory must be empty. A failed run creates a failed manifest; choose a fresh directory for another attempt. The 200 survey replicate fits per model are intentional. All logistic models use a fixed ridge penalty of 0.16 to handle sparse-category separation; the main adjusted model is also fit at 0.04 and 0.64. See the analysis-plan amendment. Only aggregate tables are exported.

## Outputs

- `manifest.json`: input and code hashes, package versions, status and BRR settings.
- `sample_flow.csv` and `missingness.csv`: eligibility and item selection.
- `observed_rates.csv`: descriptive participation and enrollment-destination estimates.
- `coefficients.csv`, `model_summary.csv`: model specifications and estimates with BRR uncertainty.
- `predictive_margins.csv`, `ses_gaps.csv`: weighted standardized probabilities and paired top-bottom contrasts.
- `gpa_support.csv`: sample support for GPA comparisons.

Do not publish estimates unless the manifest is complete and the results have been reviewed. Survey weights account for specified unit response patterns, not necessarily transcript or item nonresponse. Confidence intervals are pointwise, and adjustments for observables are not causal decompositions.
