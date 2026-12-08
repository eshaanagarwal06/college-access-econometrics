# Empirical validation and results memo

Date: December 8, 2026. Source: uploaded HSLS file, same SHA-256 as GitHub main's historical manifest. New pipeline executed twice with all 200 replicate weights; all seven machine-readable CSVs were identical across runs (exact pandas equality). Eight focused synthetic tests passed: classification/nesting, weighted means, asymmetric analytic bounds, negative-increment grid bounds, zero-denominator failure, paired full-centered BRR, tied weighted ranks, invalid codes/weights. Independent scalar weighted-average calculation across all 201 weight vectors matched main contrast and standard error to 1e-12. The historical full test suite was reviewed previously but not rerun; those models and tests are superseded. No claim of clean-environment reproduction. Data loading initially exceeded runtime memory; chunked reading fixed it. Python/package versions and source hashes are in `results/concentration/manifest.json`.

## Main verified results

Eligible domain n=15,909; weighted total 4,133,579.624142, matching NCES Table 27 rounded sum 4,133,580. Main probabilities are confirmed shares, not point-identified actual attendance when classifications are missing.

| Outcome | Top-bottom gap (pp) | Upper-end ratio (%) | 95% pointwise CI (%) |
|---|---:|---:|---:|
| Any | 39.38 | 34.52 | 28.22–40.82 |
| First four-year | 54.35 | 47.90 | 39.42–56.38 |
| First moderate/high | 51.76 | 53.65 | 45.29–62.00 |
| First high | 30.91 | 71.13 | 63.87–78.38 |

Primary confirmed-outcome contrast 36.603 percentage points (SE 4.321; 95% CI 28.133–45.073). Conservative estimated classification interval [16.414, 54.108] pp; approximate outer sampling region [7.218, 64.004] pp. Endpoints are not the same as a confidence interval for the confirmed contrast. The minimum feasible high-selectivity Q5–Q1 gap is 20.45 pp over the full and all replicates, so no ratio denominator instability. Vertex index changes for general attendance can reflect ties, not necessarily a genuinely different optimum. The normal approximation for bounds is not a finite-sample guarantee.

Imputed fallback contrast 36.707 pp, nearly unchanged. Decile ratio difference 32.508 pp (95% CI 23.470–41.547), with rank groups recomputed per replicate; not the same estimand as the quintile measure. Absolute top-minus-bottom increment difference 14.598 pp (95% CI 8.639–20.558); conservative lower endpoint 3.300 pp (95% CI -2.959–9.559). The absolute contrast does NOT survive adverse classification and sampling uncertainty at the same level. The earlier exploratory lower endpoint was about 3.39 pp; final implementation allows adverse assignments independently across both outcomes, giving 3.30 pp. Use these new outputs, not earlier rounded values. Intermediate point estimates increase, but no claim that every adjacent cross-outcome difference is statistically distinguishable.

## Interpretation for writing

The Q4–Q5 increase represents a larger fraction of the Q5–Q1 gap for highly selective first attendance than for any attendance. The result is descriptive, scale-dependent, and may partly reflect a ceiling in general participation. Does not establish a causal effect of SES, a specific admission mechanism, or superiority of one institution type. The two endpoints for the contrast are conservative because cross-outcome nesting is relaxed. Unresolved survey unit nonresponse and misclassification of observed values are not bounded. No preregistration claim: design was selected after exploratory results. The Pell Institute figure and NCES indicator are close precedents; final novelty is subject to faculty review.

## Remaining pre-publication tasks

Confirm full Appendix L selectivity composite construction and full survey instrument routing, reconcile exact NCES Digest Table 302.44 denominator, review disclosure rules and AI-use / faculty approval requirements, and reproduce in a clean user environment. No raw microdata, student IDs or fine cross-tabulations are included in the package. No public repository changes, no manuscript yet. The new pipeline is ready for user review and manuscript development conditional on these checks; not a claim of journal acceptance.

## Repository-ready update validation — December 8, 2026

The reorganized runner was rerun on the same uploaded Stata file under Python 3.13.5, NumPy 2.3.5 and pandas 2.2.3. All seven CSVs matched the earlier validated run exactly using pandas assert_frame_equal(check_exact=True). Nine tests passed, including the added end-to-end synthetic Stata file run, its hand-calculated equal increment ratios, output row counts and refusal to overwrite. The two optional figures were generated successfully. The estimator and classification rules are unchanged. The old tests are no longer part of the active pipeline. Local Mac installation, local results and publication checks are pending; no commits or pushes made.

Migration script: tested in a disposable Git fixture with the baseline SHA substituted only in the fixture. Confirmed branch creation, removal of superseded tracked files, backup of ignored historical results, preservation of raw data, and safe refusal of a second migration on a dirty tree. Actual user checkout has not been changed or tested.
