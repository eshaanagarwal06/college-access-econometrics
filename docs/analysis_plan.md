# Analysis plan

## Question and scope

Is the top-to-bottom SES gap in confirmed attendance at a highly selective first postsecondary institution more concentrated between the fourth and fifth SES quintiles than the corresponding gap in any postsecondary attendance?

The contribution is a descriptive comparison of the shape of attendance gaps, rather than their size alone. The two supporting questions concern intermediate institutional categories and sensitivity to uncertain outcomes and alternative measures. The design was selected after exploratory estimates; it is not preregistered. There are no regression controls or causal identification claims.

## Population and outcomes

Use the HSLS:09 2009–16 PETS/PEAR v1.0 public-use student file, with baseline SES and second-follow-up attendance through February 2016. The target population is the fall 2009 ninth-grade cohort represented by the baseline-to-second-follow-up longitudinal weight, alive at follow-up. The analytic domain consists of positive `W4W1STU` weights and valid baseline SES quintiles. Students who did not attend college, did not complete high school or have uncertain attendance/destination information are not dropped on those grounds. The unit is the student.

Four nested outcomes: any postsecondary attendance; first four-year institution; first moderately or highly selective four-year institution; first highly selective four-year institution. Any attendance includes eligible trade-school and non-degree attendance after high school. Institutional outcomes use the first reported institution, not the most selective institution ever attended. See the data dictionary for routing and definitions.

## Weighted estimates

For outcome k and SES group q, let w_i be the full survey weight and L_ik and U_ik be confirmed and possible binary indicators. Both are defined for every student in the analytic domain. The weighted confirmed share is

`P_lower(q,k) = sum(w_i * L_ik) / sum(w_i)` within group q.

The possible share `P_upper(q,k)` replaces L with U. Confirmed events have L=U=1; confirmed non-events have L=U=0; unresolved events have L=0, U=1. Under correct known classifications these are lower and upper bounds on the outcome probability, not a point identification of the actual rate. No complete-case denominator is used. The primary rule uses the original attendance survey field (which can incorporate logical inference); a sensitivity rule fills its missing values with the NCES imputed composite.

For a given outcome, use the confirmed probabilities P1 through P5:

- Total gap: `G = P5 - P1`.
- Top adjacent increment: `T = P5 - P4`.
- Upper-end ratio: `R = T / G`.
- Primary contrast: `theta = R_highly_selective - R_any`.

If the four adjacent increments were equal, R would be 0.25. The ratio measures the contribution of one increment to a probability gap, not the proportion of attendees from Q5 or a standard inequality index. It is not constrained to [0,1] if a gradient is nonmonotone. Positive total gaps are required. Report all group probabilities and total gaps to make normalization transparent.

## Classification bounds

Treat the probabilities for Q1, Q4 and Q5 as lying within their group-specific confirmed-to-possible intervals. The ratio is linear-fractional; if `P5_lower - P1_upper > 0`, its minimum and maximum over the rectangle occur at corners. Evaluate all eight corners, rather than assigning every unknown case identically across groups. Enforce this denominator condition for every weight vector.

Let `R_low(k)` and `R_high(k)` denote the extrema for outcome k. A conservative interval for the difference is

`[R_low(highly_selective) - R_high(any), R_high(highly_selective) - R_low(any)]`.

Cross-outcome nesting is relaxed in forming the difference interval, so the bounds need not be sharp. They concern item-level classification uncertainty conditional on accurate known classifications and the weighted domain; they do not bound unit nonresponse, mismeasurement of confirmed outcomes or SES error.

## Survey inference

Use `W4W1STU` and 200 matching BRR weights, with the full estimate at index zero. Recompute every probability, ratio, contrast and bound endpoint for each replicate. Following NCES 2018-140, equation 6-1, the variance is `sum((theta_r - theta_full)^2) / 200` (full-estimate centered; no Fay factor). Construct pointwise normal 95% intervals with 1.95996398454 times the standard error. Paired differences are formed within replicate, not by adding separate variance estimates.

For a conservative estimated classification interval `[a,b]`, report the approximate outer sampling region `[a - 1.96*SE(a), b + 1.96*SE(b)]`. This uses a Bonferroni argument for the two one-sided tails under approximate normality. Extrema may be nonregular; this is not an exact or uniformly valid confidence set. No failed replicates may be omitted. The minimum feasible denominator and optimizing-vertex changes are recorded for inspection.

## Sensitivity checks

1. Classification bounds and the imputed participation fallback described above.
2. Absolute contrast `K = (P5-P4) - (P2-P1)`, compared between highly selective and any attendance; analogous linear interval bounds use the adverse endpoints of each signed term. Report the unfavorable bound result, not just the confirmed contrast.
3. Weighted SES deciles using baseline `X1SES`. Group identical scores, assign each unique score a weighted midpoint rank, and use ten equal rank intervals. Recompute boundaries under each weight vector. The top increment is D10 minus D9, the denominator D10 minus D1, and equal increments imply 1/9. This is a related but distinct sensitivity estimand, not an exact replication of the quintile contrast.

## Interpretation

The study measures relative gap concentration on the probability scale. A smaller total gap can have a higher ratio. A participation ceiling near 100%, differing outcome prevalence and choice of scale may contribute to the shape. No controls are needed to describe the unconditional cohort gradient; it cannot separate admissions, preferences, preparation, resources or information. SES is not income alone. First-institution selectivity is not college quality, degree completion or earnings. Findings concern one historical cohort and observation window. Intermediate categories are descriptive comparisons; do not claim all adjacent differences are statistically distinguishable or interpret pointwise intervals as simultaneous inference.
