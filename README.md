# College access and socioeconomic status

**Python replication — v0.1 (not yet validated on the original HSLS data)**

A migration of the original Boston University EC224 econometrics project, *Socioeconomic Status and Access to Highly Selective Colleges: Evidence from the High School Longitudinal Study*. No Stata installation required. The source paper's original code (pp. 40–47) is the basis for this implementation. The PDF is not bundled because it includes personal identifiers and comments.

## Setup

Python 3.10+ is required. From this directory:

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\activate` on Windows PowerShell (use ` .\.venv\Scripts\Activate.ps1` if needed) or `source .venv/bin/activate` on macOS/Linux. Then:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

Put the original data file in `data/raw/` (see `data/README.md`), then run:

```bash
college-access --input data/raw/hsls_17_student_pets_sr_v1_0.dta --out results
```

Or use `python -m college_access.pipeline` with the same arguments. If any original-paper benchmark fails, the command exits with status 2 after writing the results. Do not treat failures as a reason to change models until the numbers match; diagnose differences and document them.

## What is implemented

- Original negative missing codes, selectivity definition, pre-restriction math standardization, positive weights and complete-case sample.
- Weighted LPM, logit, probit, full logit, SES×GPA interaction, full LPM and weighted 2SLS; also a common-IV-sample LPM.
- Respondent-level weighted sandwich standard errors; predictive margins and top-minus-bottom contrasts with delta-method intervals.
- Instrument relevance and a regression-based endogeneity diagnostic; Wald tests for SES and all race indicators.
- Machine-readable coefficients, sample flows, observed rates, weighted/unweighted descriptive statistics, predictive margins, model summaries and benchmark comparisons for a later research website.
- Synthetic-data software tests. These are not evidence about college enrollment.

## Replication notes / methodological limitations

1. The source text and Stata output disagree on the simple LPM intercept. The output and regression table (p. 19) give −0.06372672, which is used as the benchmark rather than the prose's −0.024. The sample's unweighted descriptive statistics are reported separately from weighted summaries (the source prose incorrectly says all are weighted).
2. The original do-file uses Stata factor variables without explicit base categories; this implementation uses the lowest observed category for each factor. The paper's prose claims a White reference group but the regression table includes a White coefficient. Individual category coefficients should be reconciled after inspecting raw codes and Stata omissions. The original full logit drops 36 observations due to perfect prediction; the Python pure-level filter approximates this, logs each dropped level and cannot detect all types of separation. Its actual behavior on HSLS is unverified.
3. We normalize positive weights to mean one; WLS/2SLS use an HC1 respondent-level sandwich, while logit/probit use the weighted score outer product and observed Hessian with n/(n−1). These are explicit choices, not a guarantee of exact Stata covariance parity. Normal-reference inference is used in exported intervals and p-values. The design does not yet incorporate NCES strata, PSU or replicate weights. Consult the HSLS technical documentation before making population inference claims.
4. Baseline SES is excluded from the complete-case restriction until IV estimation, just as in the do-file. Earlier SES may affect enrollment independently of later SES, so the IV exclusion restriction is doubtful. The original Hausman test reports a non-positive-definite covariance warning. We do not reproduce it as valid inference; instead the pipeline reports a weighted robust control-function diagnostic under IV assumptions, alongside the first-stage Wald statistic. The original reported first-stage F is not used as an exact benchmark because the final Stata command follows an unweighted IV fit.
5. The outcome is observed first-institution selectivity among complete cases, not a college admissions decision or a probability for every high-school student. Control variables include potential mediators and components of the SES index. No causal claim is supported by this replication alone.
6. The 26 benchmark checks are taken from the paper's printed regression table, margin outputs and rounded prose for the IV results. They are not run against real data yet. Preserve and investigate any discrepancies, including same-sample versus changing-sample estimates.

## Project structure

```text
src/college_access/data.py      # ingest and clean
src/college_access/models.py    # estimators and marginal predictions
src/college_access/pipeline.py  # CLI, aggregate exports and benchmarks
tests/test_replication.py       # software tests using artificial data
data/README.md                  # data access instructions
results/                        # generated aggregate files (not tracked yet)
```

## Next steps

Run against the actual HSLS dataset and reconcile every benchmark; inspect the codebook and complex survey design; add categorical SES and sensitivity analyses; validate exact contrast estimates and intervals; then publish a research website from verified aggregate results. Review privacy and data redistribution before committing any source paper or real-data outputs.
