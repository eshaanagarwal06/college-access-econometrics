# Data dictionary and survey audit

Source: NCES HSLS:09 public-use 2009–16 PETS/PEAR v1.0 Stata file. Exact input SHA-256: `4d37aa9e921592462e3aee344aced0ee5a1bb8652400201ca731e3c448880dd7`. The 1.35 GB file has 23,503 student records. No student records are included in this package.

## Verified variables

The following names, labels, and codes were checked directly in the embedded Stata metadata on December 8, 2026. `STU_ID` is used only to validate uniqueness and never exported.

| Variable | Valid codes / meaning | Missing or inapplicable labels |
|---|---|---|
| X1SESQ5 | 1 lowest, 2 second, 3 third, 4 fourth, 5 highest | -8 nonrespondent |
| X1SES | continuous baseline SES composite (decile sensitivity only) | -8 nonrespondent |
| S4EVRATNDCLG | 0 no, 1 yes: attended college by end of February 2016 | -9 missing, -8 nonrespondent, -6 component not applicable |
| X4EVRATNDCLG | 0 no, 1 yes: imputed version of participation field | -8, -6 |
| X4PS1SELECT | 1 highly selective four-year; 2 moderately selective four-year; 3 inclusive four-year; 4 unclassified four-year; 5 unclassified two-year; 6 unclassified less-than-two-year | -9, -8, -7 legitimate skip, -6 |
| X4PS1LEVEL | 1 four-year, 2 two-year, 3 less than two-year | -9, -8, -7, -6 |
| X4FB16ENRSTAT | 1 standard enrollee, 2 delayer, 3 leaver, 4 delayer-leaver, 5 never enrolled | -9, -8, -6 |
| W4W1STU | full baseline–second follow-up longitudinal student weight | zero = not in weighted domain |
| W4W1STU001–200 | matching BRR replicate weights | zero valid for a replicate |

Negative reserve codes are validated by field, then converted to missing; a legitimate skip is not itself proof of nonattendance. See NCES 2018-140 section 7.4, Table 38. Baseline SES is a composite of household income, parental education, and occupational prestige; the paper uses the original baseline composite, not the later revised prestige version. See section 7.5.1. Do not call it income quintiles.

## Classification

No enrollment requires reported no attendance and no contradictory valid institution or timing evidence. Reported attendance plus valid selectivity assigns a destination unless institution level disagrees. A known level alone distinguishes four-year (unclassified selectivity) and shorter institutions. Reported attendance with no usable destination becomes unknown destination. Missing/conflicting attendance remains unresolved. Imputed participation is used only as a fallback sensitivity. The first reported institution is not necessarily the most selective institution attended later.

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

Question marks contribute 0 to confirmed shares and 1 to possible shares, never interpreted as observed zeros. All students remain in denominator. The imputed fallback is not a substitute for the full missingness bounds.

## Official survey documentation verified

Duprey et al. (2018), *High School Longitudinal Study of 2009 (HSLS:09) Base-Year to Second Follow-Up Data File Documentation*, NCES 2018-140: https://nces.ed.gov/pubs2018/2018140.pdf#page=137 . Sections 6.3.1.1 and 6.4.5 specify W4W1STU for combining base-year and second-follow-up student data, representing the target ninth-grade population alive at follow-up. Table 27 (printed p.101) gives 15,909 respondents and weighted sum 4,133,580 (rounded); the actual analysis matches both. Section 6.5.1, equation 6-1, printed p.127, directly verified by viewing the page: variance = (1/200) sum of squared differences from the full-weight estimate, not Fay BRR. Section 6.7.1.3 reports a 62.5% weighted unit response rate before adjustment; weights do not guarantee absence of bias. Section 6.8 describes item imputation; section 6.9 addresses disclosure protection. Source: https://nces.ed.gov/statprog/handbook/hsls09_dataquality.asp .

NCES 2019 indicator describes selectivity by entering students' test scores and reports 7% versus 37% highly selective first institution among low/high SES attendees: https://nces.ed.gov/programs/coe/indicator/tbe/educational-attainment-and-poverty . This is a qualitative external benchmark, not an exact replication of our cohort denominator or classification convention. Our observed confirmed attendee shares are roughly 5.5% and 36.6%; do not claim the two are identical. Exact Digest table reconciliation and the full Appendix L composite construction / questionnaire routing remain outstanding because those documents could not be reopened in this session. Dataset labels and applicable weights/variance have been verified. Before external publication confirm exact composite construction and disclosure rules with the original documentation.
