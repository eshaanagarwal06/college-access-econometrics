# Analysis plan — socioeconomic inequality and selective higher education

Status: implementation proposed; empirical results pending. This is an analysis plan for a standalone observational study, not a preregistration or a confirmatory causal design. Decisions are recorded transparently; the separation amendment below was made after inspecting numerical diagnostics, not final substantive estimates.

## Population, data, outcomes

Use NCES HSLS:09 2009–16 PETS/PEAR v1.0 public-use student file, `hsls09_16_student_pets_pear_v1_0.dta`. The cohort began ninth grade in fall 2009. The primary outcome uses the second-follow-up first post-high-school institution selectivity composite `X4PS1SELECT`: category 1 is highly selective four-year; 2, 3, 5, 6 are other destinations; category 4 is unclassified four-year and excluded from the primary analysis. In sensitivity analysis include category 4 in the not-confirmed-highly-selective group. Missing and inapplicable codes are never interpreted as no enrollment. The primary estimand is a conditional enrollment-destination disparity among respondents with observed classifiable destinations and complete covariates, not an admission rate or access probability for the entire ninth-grade cohort. Two-year and shorter institutions are non-highly-selective four-year destinations even when their own selectivity is unclassified.

Report separately the weighted proportion who answered yes to `S4EVRATNDCLG` (ever attended college by end of February 2016) by baseline SES among observed responses. Do not multiply this by the primary conditional destination rates or treat the question and composite as identical universes. PEAR is present in the file but the primary analysis uses wave 4, not enrollment through 2021.

## Model sequence

Primary SES = `X1SESQ5` (ninth grade), with quintile 1 reference. Earlier measurement offers a clear temporal starting point; it is not exogenous. Fit all main models on the same complete-case sample with positive `W4W1STU` weights:

- M1 categorical SES only.
- M2 add baseline sex, race/ethnicity, dual-first-language category.
- M3 add baseline school sector and locale.
- M4 add baseline math score (NCES standardized theta score divided by 10, not a new sample z score) and student educational expectations.

Prespecified expectations pooling: 1–4 high school through associate's degree; 5–6 start/complete bachelor's; 7–10 start/complete graduate or professional degree; 11 don't know. Sector 1 public, 2–3 private; language 1 English only, 2–3 other or dual. Reference groups: SES 1, male (sex 1), White non-Hispanic (race 8), English-only language (1), public (1), city (locale 1), bachelor's expectation group (2). Race codes 1–8 follow NCES labels and are not assumed ordered. Parent education is part of the SES composite and not added as an independent confounder; parent questionnaire expectations are omitted from the primary model to avoid an additional response-selection problem. School and achievement are potentially on pathways or jointly determined with SES; changes across models are descriptive, not mediation or causal effects.

## Extensions

- S1 weighted LPM, same sample/covariates; predictions may lie outside [0,1].
- S2 include unclassified four-year destinations as not confirmed highly selective. Sample changes; contrast is sensitivity to both definition and composition.
- S3/S4 compare base-to-follow-up and second-follow-up weights on the identical common positive-weight sample.
- E1–E4: common sample with valid transcript GPA and both SES waves, use W4W1W2W3STU (covers the four student survey waves; it does NOT specifically adjust for high-school transcript response). Compare baseline model, add GPA, fit categorical SES × continuous centered GPA, substitute first-follow-up SES. Interpret this extension as weighted complete-case exploratory analysis; document lack of a matching transcript-plus-wave-4 weight and assess it before population claims. Report overlap by SES and within ±0.25 GPA of each plotted value; do not interpret unsupported predictions. A nonlinear GPA spline, transcript-response sensitivity, and a direct cohort-wide access outcome with aligned measurement windows are planned, not implemented.

## Survey inference

Use all 200 matching NCES BRR weights per full weight. NCES 2018-140 section 6.6, equation (6-1), printed p.127 specifies `Var(theta) = sum((theta_r-theta)^2)/200`. No Fay multiplier. For coefficients and standardized probabilities, refit on the fixed analysis domain using each replicate's weights, and average each replicate's predictions using its own weights. Use normal-reference 95% intervals (not truncated at 0/1); contrasts use paired replicate differences. Failed fits abort the run; do not silently drop replicates, alter groups, or switch estimators. The fixed ridge penalty below is used for every logistic fit, including all replicates. BRR measures sampling variability of the penalized estimator; it does not correct shrinkage bias or guarantee nominal coverage. Penalized coefficient Wald p-values are omitted. Margins and contrasts have approximate pointwise normal intervals. Report pointwise intervals, not simultaneous bands; no fishing for p-values. No IV or causal claims.

`W4W1STU` adjusts for base-year and second-follow-up student response; W4STUDENT is for second follow-up alone. `W4W1W2W3STU` is for multiround student response. Weights do not eliminate item missingness or conditional selection; missingness by quintile and observed-vs-complete-case rates are reported. Review the composite sources and weight appropriateness for this exact analysis before final national claims. No claim of representativeness for all students is made here.

## Reproducibility

The command reads only named variables and weights, keeps input unchanged, hashes input and analysis code, records package versions, fails visibly on invalid data/failed replicates, and writes aggregates only. Keep microdata local. Use the generated manifest with every results release. Synthetic tests verify numerical algorithms and execution; actual estimates require the NCES file. Review codebook labels, missingness, convergence, support and estimates before drafting results. A separate paper and website should read validated aggregate outputs, not manually entered numbers.

## Documentation

- NCES, *HSLS:09 Base-Year to Second Follow-Up Data File Documentation*, NCES 2018-140, sections 6.3, 6.5–6.6, table 29 and equation 6-1: https://nces.ed.gov/pubs2018/2018140.pdf
- NCES HSLS available data: https://nces.ed.gov/surveys/hsls09/hsls09_data.asp
- NCES Online Codebook: https://nces.ed.gov/datalab/onlinecodebook/
- NCES Handbook of Survey Methods, HSLS:09 data quality: https://nces.ed.gov/statprog/handbook/hsls09_dataquality.asp

## Numerical-method amendment (2026-12-08)
The unpenalized M2 diagnostic found 16 of 200 replicate failures, all full rank, with quasi-separation in race code 4 (five replicates) or 7 (eleven). Do not change racial categories or discard students. Use ridge-penalized weighted logistic regression consistently across M1–M4 and every logistic robustness model, with fixed lambda 0.16 and all slopes penalized but intercept unpenalized. Maximize the weighted log likelihood minus lambda/2 times the sum of squared slopes; normalize weights to sum to the fixed domain sample size in each fit (zero weights remain zero). This is weak shrinkage on the stated coefficient scales, not a tuned prediction model; treatment coding and variable scaling affect shrinkage. Check M4 at lambda 0.04 and 0.64 and retain the unpenalized LPM as an alternative estimator. No penalty selected using statistical significance. BRR replicate refits include the same penalty and replicate-specific standardization of predicted probabilities. If a category is unsupported in a replicate its coefficient is regularized rather than independently identified. Do not interpret rare-group coefficients as precise population effects. See Mansournia et al. (2018), Separation in Logistic Regression: Causes, Consequences, and Control, American Journal of Epidemiology, https://doi.org/10.1093/aje/kwx299. This is a ridge method, not Firth estimation.
