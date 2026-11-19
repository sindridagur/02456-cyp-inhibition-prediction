# Results

A place to store overview of the results, only models that could go in the report should be added. Models shoul always be picked from val score **not test**.


| Date | Who ran | Commit hash | Task | Model / settings | Seed(s) | Val score (if multiple runs then range) | #Runs | Comment |
|------|-----|--------|------|------------------|-------|-----------|------|------|
| 2026-11-17 | Hinrik | `e715578` | Task 3: Classification baseline | Atom-JEPA default, V100 | 42–46 | Macro MCC 0.2387–0.2921 | 5 | Mean 0.2726. |
| 2026-11-17 | Hinrik | `0efcae6` | Task 3: Regression baseline | Atom-JEPA default, V100 | 42–46 | Macro ST-RAE 0.6738–0.7147 | 5 | Mean 0.6940. |
| 2026-11-18 | Hinrik | `0efcae6` | Task 3: Classification | Atom-JEPA, fully frozen encoder, V100 | 0 | Macro MCC 0.1626 | 1 | Initial comparison of fine-tuning settings using seed 0. |
| 2026-11-18 | Hinrik | `0efcae6` | Task 3: Regression | Atom-JEPA, fully frozen encoder, V100 | 0 | Macro ST-RAE 0.7719 | 1 | Initial comparison of fine-tuning settings using seed 0. |
| 2026-11-18 | Hinrik | `0efcae6` | Task 3: Classification | Atom-JEPA, encoder LR `3e-6`, V100 | 0 | Macro MCC 0.2895 | 1 | Initial comparison of fine-tuning settings using seed 0. |
| 2026-11-18 | Hinrik | `0efcae6` | Task 3: Regression | Atom-JEPA, encoder LR `3e-6`, V100 | 0 | Macro ST-RAE 0.7106 | 1 | Initial comparison of fine-tuning settings using seed 0. |
| 2026-11-17 | Sindri | `202cd86` | Task 3: Regression | Atom-JEPA, surrogate data, V100 | 0 | Macro ST-RAE 0.7300 | 1 | Novartis model-predicted surrogate data does clearly worse when simply added as training data. |
| 2026-11-17 | Sindri | `c53b8de` | Task 3: Regression | Atom-JEPA, pubchem data, V100 | 0 | Macro ST-RAE 0.6951 | 1 | Pubchem additional does not beat the mean of the baseline. |
| 2026-11-19 | Sindri | `f6504f2` | Task 3: Regression and classification | Atom-JEPA, joint head | 0 | Macro ST-RAE 0.7080, Macro MCC 0.3575 | 1 | Regression overfits, doesnt beat mean of baseline, one epoch in classification jumps and is lucky but is above all baseline classification runs. Came from different best epoch |
