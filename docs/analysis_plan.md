# Analysis plan — socioeconomic inequality and selective higher education

This document specifies the current standalone observational study. It is not a preregistration or a confirmatory causal design.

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
- E1–E4: common sample with valid transcript GPA and both SES waves, use W4W1W2W3STU (covers the four student survey waves; it does NOT specifically adjust for high-school transcript response). Compare baseline model, add GPA, fit categorical SES × continuous centered GPA, substitute first-follow-up SES. Interpret this extension as weighted complete-case exploratory analysis; document lack of a matching transcript-plus-wave-4 weight and assess it before population claims. Report overlap by SES and within ±0.25 GPA of each plotted value; do not interpret unsupported predictions. A nonlinear GPA spline and transcript-response sensitivity are planned. The cohort-wide analysis below uses a separate, aligned domain.

## Survey inference

Use all 200 matching NCES BRR weights per full weight. NCES 2018-140 section 6.6, equation (6-1), printed p.127 specifies `Var(theta) = sum((theta_r-theta)^2)/200`. No Fay multiplier. For coefficients and standardized probabilities, refit on the fixed analysis domain using each replicate's weights, and average each replicate's predictions using its own weights. Use normal-reference 95% intervals (not truncated at 0/1); contrasts use paired replicate differences. Failed fits abort the run; do not silently drop replicates, alter groups, or switch estimators. The fixed ridge penalty described below is used for every logistic fit, including all replicates. BRR measures sampling variability of the penalized estimator; it does not correct shrinkage bias or guarantee nominal coverage. Penalized coefficient Wald p-values are omitted. Margins and contrasts have approximate pointwise normal intervals. Report pointwise intervals, not simultaneous bands; no fishing for p-values. No IV or causal claims.

`W4W1STU` adjusts for base-year and second-follow-up student response; W4STUDENT is for second follow-up alone. `W4W1W2W3STU` is for multiround student response. Weights do not eliminate item missingness or conditional selection; missingness by quintile and observed-vs-complete-case rates are reported. Review the composite sources and weight appropriateness for this exact analysis before final national claims. No claim of representativeness for all students is made here.

## Reproducibility

The command reads only named variables and weights, keeps input unchanged, hashes input and analysis code, records package versions, fails visibly on invalid data/failed replicates, and writes aggregates only. Keep microdata local. Use the generated manifest with every results release. Synthetic tests verify numerical algorithms and execution; actual estimates require the NCES file. Review codebook labels, missingness, convergence, support and estimates before drafting results. A separate paper and website should read validated aggregate outputs, not manually entered numbers.

## Documentation

- NCES, *HSLS:09 Base-Year to Second Follow-Up Data File Documentation*, NCES 2018-140, sections 6.3, 6.5–6.6, table 29 and equation 6-1: https://nces.ed.gov/pubs2018/2018140.pdf
- NCES HSLS available data: https://nces.ed.gov/surveys/hsls09/hsls09_data.asp
- NCES Online Codebook: https://nces.ed.gov/datalab/onlinecodebook/
- NCES Handbook of Survey Methods, HSLS:09 data quality: https://nces.ed.gov/statprog/handbook/hsls09_dataquality.asp

## Penalized logistic estimation
Sparse demographic categories can cause quasi-complete separation in survey replicates. Retain all categories and observations. Use ridge-penalized weighted logistic regression consistently across M1–M4 and every logistic robustness model, with fixed lambda 0.16 and all slopes penalized but intercept unpenalized. Maximize the weighted log likelihood minus lambda/2 times the sum of squared slopes; normalize weights to sum to the fixed domain sample size in each fit (zero weights remain zero). This is weak shrinkage on the stated coefficient scales, not a tuned prediction model; treatment coding and variable scaling affect shrinkage. Check M4 at lambda 0.04 and 0.64 and retain the unpenalized LPM as an alternative estimator. The penalty is fixed, not selected using statistical significance. BRR replicate refits include the same penalty and replicate-specific standardization of predicted probabilities. If a category is unsupported in a replicate its coefficient is regularized rather than independently identified. Do not interpret rare-group coefficients as precise population effects. See Mansournia et al. (2018), Separation in Logistic Regression: Causes, Consequences, and Control, American Journal of Epidemiology, https://doi.org/10.1093/aje/kwx299. This is a ridge method, not Firth estimation.

## Cohort-wide pathways through February 2016

**Question.** How do postsecondary participation and the first reported
institutional destination jointly vary with baseline SES? The domain is all
records with positive `W4W1STU` and known `X1SESQ5`. No restriction on GPA,
academic covariates, or college attendance is imposed. NCES 2018-140, section
6.5, identifies `W4W1STU` for base-year and second-follow-up student data;
use all 200 corresponding BRR weights. This is not a claim to observe
every member of the original cohort.

**Timing and measurement.** The NCES second-follow-up instrument, S4 B12,
B14 and I01–I05, defines attendance between high-school exit/completion
and February 2016, excluding attendance during high school and after the
cutoff. `X4PS1SELECT` and `X4PS1LEVEL` describe the first reported post-high-school
institution, not the most selective institution ever attended. NCES notes
that a small number of respondents report a first institution with a later
start date than another reported institution. Therefore the estimand uses
the first *reported* destination, not a reconstructed chronological history.
The primary participation field `S4EVRATNDCLG` may include logically inferred
responses. Use NCES's imputed composite `X4EVRATNDCLG` only as a fallback for
missing reported participation in a sensitivity analysis.

**Classification.** Code 0 participation with no contradictory enrollment
evidence is nonparticipation. Code 1 is participation. Map valid selectivity
codes 1–6 to highly selective, moderately selective, inclusive, unclassified
four-year, or less-than-four-year (codes 5–6). When selectivity is missing
and the institution level is known, classify shorter institutions as
less-than-four-year and four-year institutions as unclassified. A disagreement
between observed level and selectivity leaves the destination unknown. A
reported nonparticipant with valid first-institution information or enrollment
status 1–4, or reported participant with `X4FB16ENRSTAT=5`, is treated as
unresolved participation rather than forced into a destination. Missing
participation remains unresolved even if other evidence is present. This
conservative rule will be evaluated using the aggregate response-pattern audit.
Negative survey codes are not valid outcomes.

**Estimands and inference.** Compute weighted shares of all eight
mutually exclusive categories by quintile, with the same denominator within
each quintile. Use full and replicate survey weights separately, then compute
paired BRR differences for adjacent quintiles, Q5–Q1, and the contrast
(Q5–Q4)–(Q2–Q1) in confirmed highly selective enrollment. All estimates
are on the probability scale, not percentages.

For each quintile, the lower bound for highly selective access is the
confirmed highly selective share; the upper bound additionally treats all
unclassified four-year, unknown enrolled destinations and unresolved
participation as potentially highly selective. The analogous enrollment
bounds include confirmed enrollment versus everyone other than confirmed
nonparticipants. The gap is bounded by lower(Q5)–upper(Q1) and
upper(Q5)–lower(Q1). These are worst-case classification bounds conditional
on the survey domain and accuracy of resolved classifications, not confidence
intervals or bounds for survey unit nonresponse. Approximate pointwise
BRR intervals apply to the individual estimated endpoints. Zero-event
cells may have degenerate BRR intervals; this does not prove zero population
risk. No simultaneous confidence set is claimed.

**Descriptive decomposition.** Restrict to resolved participation; define
A as enrollment probability and S as the highly selective share among
enrollees. Then access = A*S. The top-bottom gap equals
(A5−A1)*(S5+S1)/2 + (S5−S1)*(A5+A1)/2. Evaluate the formula with
confirmed selective destinations only and under a sensitivity scenario
assigning all uncertain enrolled destinations to highly selective. The two
scenarios do not themselves bound the individual decomposition components.
Unresolved participation is excluded from both factors, not coded as
nonenrollment. Use paired replicates for both components and their difference.
This is a descriptive arithmetic decomposition, not a causal attribution.

**Sources.** NCES second-follow-up student instrument, S4 B12, B14, I01–I05:
https://nces.ed.gov/surveys/hsls09/pdf/HSLS09_Second_Follow-up_Student_Instrument.pdf
NCES 2018-140, sections 6.5–6.6:
https://nces.ed.gov/pubs2018/2018140.pdf
The official NCES indicator on young adult outcomes by SES provides a
useful external descriptive comparison, but its weights and denominator
must be reconciled before treating it as a numerical benchmark:
https://nces.ed.gov/programs/coe/indicator/tbe/educational-attainment-and-poverty
