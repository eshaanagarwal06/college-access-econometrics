# Data dictionary

## Source and sample

HSLS:09 public-use 2009–16 PETS/PEAR v1.0 student Stata file, `hsls09_16_student_pets_pear_v1_0.dta`. The file contains 23,503 records. Use only baseline and second-follow-up measures; the later administrative-record variables are not part of this study. See [Data access](../data/README.md) for the file fingerprint.

The analytic sample is 15,909 students with positive `W4W1STU` and valid baseline SES quintiles. The weighted total is approximately 4,133,580, consistent with NCES 2018-140 Table 27 (printed p. 101). Student IDs are used only to check uniqueness and never exported.

## Variables used

Codes are from the embedded Stata metadata; definitions are from the sources in [References](references.md).

| Field | Meaning and valid values | Reserve codes |
|---|---|---|
| `STU_ID` | Unique student identifier | Missing/duplicate IDs rejected |
| `X1SESQ5` | Original baseline SES quintile: 1 lowest to 5 highest | -8 |
| `X1SES` | Original continuous baseline SES composite (decile sensitivity only) | -8 |
| `S4EVRATNDCLG` | Postsecondary attendance through February 2016: 0 no, 1 yes | -9, -8, -6 |
| `X4EVRATNDCLG` | Imputed version of the attendance field: 0 no, 1 yes | -8, -6 |
| `X4PS1SELECT` | First institution selectivity: 1 highly selective four-year; 2 moderately selective four-year; 3 inclusive four-year; 4 unclassified four-year; 5 unclassified two-year; 6 unclassified less-than-two-year | -9, -8, -7, -6 |
| `X4PS1LEVEL` | First institution level: 1 four-year; 2 two-year; 3 less-than-two-year | -9, -8, -7, -6 |
| `X4FB16ENRSTAT` | Enrollment timing/status: 1 standard enrollee; 2 delayer; 3 leaver; 4 delayer-leaver; 5 never enrolled | -9, -8, -6 |
| `W4W1STU` | Baseline-to-second-follow-up longitudinal student weight | Zero excludes record from domain |
| `W4W1STU001`–`W4W1STU200` | Matched replicate weights | Zero valid in a replicate |

Reserve codes denote missing (-9), nonrespondent (-8), legitimate skip (-7) or component not applicable (-6), as applicable to the field. They are converted to missing after validation; a legitimate skip is not proof of nonattendance. Unexpected categorical codes, nonfinite or negative weights, and duplicate or missing IDs cause an error. The continuous SES value must be finite and not -8 for the decile sensitivity. Weights are checked before filtering. No raw records are altered or exported.

## Official construction and scope

- **Baseline SES:** NCES 2011-328, Appendix F, pp. F-16–F-17, and base-year student codebook. Combines family income, parental education and occupational prestige; some inputs are imputed. Official quintile boundaries use `W1STUDENT`. Do not substitute the revised first-follow-up SES quintiles (`X4X2SESQ5`, described in 2018 Appendix L, p. L-3), or call these income quintiles.
- **Attendance:** Second Follow-up Student Instrument, printed pp. 26–29 (B12–B14 and I01A–F). Covers college or trade school after high school completion or exit through February 2016, including online-only and noncredential coursework. Excludes high-school dual enrollment, adult high-school completion, post-February 2016 starts and foreign study-abroad institutions. Some values are logically inferred from other survey answers; the primary survey field is not exclusively direct self-report. Appendix L p. L-11 identifies `X4EVRATNDCLG` as the imputed counterpart, with a separate imputation flag. The sensitivity uses the composite only to fill missing primary-field values.
- **First institution:** Appendix L pp. L-14–L-15. First reported postsecondary institution after high school, including brief/non-degree attendance; not the reference institution, institution of eventual degree or most selective institution ever attended. `X4PS1LEVEL` derives from IPEDS `ICLEVEL`; `X4PS1SELECT` derives from 2016 IPEDS `CCUGPROF`. The NCES 2019 indicator describes the classification in terms of entering students' test scores and the 2010 Carnegie Undergraduate Profile. The study uses the released NCES categories, not independently reconstructed test-score or acceptance-rate cutoffs.
- **Timing/status:** Appendix L p. L-18 describes delayers (first enrollment more than one year after high-school completion), leavers (no credential and no longer enrolled by February 2016), delayer-leavers and standard enrollees. This field is used only as corroborating/conflicting participation evidence; it is itself a composite and may involve imputation.

## Classification implemented in `prepare_data.py`

Assign a single destination per student. The primary participation field governs attendance; in the fallback rule its missing values are filled with the NCES imputed composite. Missing participation remains unresolved. A reported no combined with valid institution evidence or timing codes 1–4 is unresolved, as is a reported yes combined with timing code 5. A nonconflicting no establishes nonattendance. A nonconflicting yes establishes attendance, with destination initially unknown.

For attendees, a valid selectivity category establishes destination if it does not conflict with known institution level. Codes 1–4 require level 1, code 5 requires level 2, code 6 requires level 3 when level is observed. If selectivity is missing but level is known, classify four-year as unclassified selectivity and the other levels as shorter institutions. A conflict between known level and selectivity leaves destination unknown. No assumptions about missing institutional selectivity are imposed in the bounds.

| Destination | Any | Four-year | Moderate/high | High |
|---|---|---|---|---|
| None | 0 | 0 | 0 | 0 |
| Shorter | 1 | 0 | 0 | 0 |
| Inclusive | 1 | 1 | 0 | 0 |
| Moderate | 1 | 1 | 1 | 0 |
| High | 1 | 1 | 1 | 1 |
| Unclassified four-year | 1 | 1 | ? | ? |
| Unknown destination | 1 | ? | ? | ? |
| Unresolved | ? | ? | ? | ? |

Question marks contribute zero to the confirmed indicator and one to the possible indicator, not an observed zero. All eligible students stay in each denominator. These four outcomes are nested; the estimator checks nesting across weights.

## Survey design

NCES 2018-140 sections 6.3.1.1 and 6.4.5 specify `W4W1STU` for combining baseline and second-follow-up student information; Table 27 confirms the analytic domain size and weighted population. Section 6.5.1, equation 6-1 (printed p. 127) specifies full-estimate-centered BRR with 200 replicates. Section 6.7.1.3 reports a 62.5% weighted unit response rate before adjustment; weighting does not guarantee absence of nonresponse bias. Section 6.8 and Appendix J describe imputation. The replicate procedure does not explicitly propagate additional SES or composite imputation uncertainty. The classification bounds do not address this or survey unit nonresponse.
