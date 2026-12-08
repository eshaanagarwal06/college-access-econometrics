# Research decision log

## 2026-12-08 — Replace the active regression framework

Base commit: `373b29abd959875fac64e15f26c72b7240856a2e` on `main`. Prior results were already observed. The original selected-attendee regressions, ridge logit and transcript extensions are not required for the new estimand. Retain them in Git history / the existing branch; do not merge or delete them automatically.

Selected the normalized difference in upper-end gap concentration between first highly selective and any college attendance. Prior exploratory analysis showed a pronounced top increment. The symmetric participation/destination decomposition was rejected as the main claim because it depends on interaction allocation. Academic preparation and application questions have close HSLS precedents; 2021 timing has administrative coverage complications. This is retrospective design selection, not preregistration. Report the absolute contrast even when its bound is inconclusive. The selected metric is scale dependent and may reflect a participation ceiling. No causal language.

Implementation changes: use standalone concentration modules and chunked Stata loading; known field codes validated; full and replicate weights checked before filtering; bounds enumerate all eight corners (no monotonicity restriction); conservative difference bounds do not enforce nesting; all 200 replicates included; decile groups recomputed per replicate using weighted tied midranks. No regression optimization. Existing repository not edited because direct Git clone was unavailable in this execution environment; the accompanying local package can be reviewed and integrated without overwriting historical code.

## Local repository migration — December 8, 2026

User requested a complete reorganization for local testing, before any commit or push. The update preserves the baseline in Git history and removes its superseded regression and decomposition modules/tests from the active branch. All older local results (including ignored files) are moved to an external backup; data/raw and existing virtual environments are untouched. The revised estimator is unchanged; the runner now reports the primary estimate and writes manifest status immediately. Retain seven essential aggregate CSVs and two optional main figures only; eliminate duplicate exhibit CSVs and the appendix figure. Local results remain ignored until reviewed. Python 3.13 and tested package versions are specified in the new lockfile. No manuscript and no remote Git changes.
