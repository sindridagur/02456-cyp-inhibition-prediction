# Results

A place to store overview of the results, only models that could go in the report should be added. Models should always be picked from val score **not test**.



## Atom-JEPA
### Baselines
| Date | Who ran | Commit hash | Task | Model / settings | Seed(s) | Val score (if multiple runs then range) | #Runs | Comment |
|------|-----|--------|------|------------------|-------|-----------|------|------|
| 2026-11-17 | Hinrik | `e715578` | Task 3: Classification baseline | Atom-JEPA default, V100 | 42–46 | Macro MCC 0.2387–0.2921 | 5 | Mean 0.2726. |
| 2026-11-17 | Hinrik | `0efcae6` | Task 3: Regression baseline | Atom-JEPA default, V100 | 42–46 | Macro ST-RAE 0.6738–0.7147 | 5 | Mean 0.6940. |

### Freezing strategies
| Date | Who ran | Commit hash | Task | Model / settings | Seed(s) | Val score (if multiple runs then range) | #Runs | Comment |
|------|-----|--------|------|------------------|-------|-----------|------|------|
| 2026-11-18 | Hinrik | `0efcae6` | Task 3: Classification | Atom-JEPA, fully frozen encoder, V100 | 0 | Macro MCC 0.1626 | 1 | Initial comparison of fine-tuning settings using seed 0. |
| 2026-11-18 | Hinrik | `0efcae6` | Task 3: Regression | Atom-JEPA, fully frozen encoder, V100 | 0 | Macro ST-RAE 0.7719 | 1 | Initial comparison of fine-tuning settings using seed 0. |
| 2026-11-19 | Hinrik | `c35b6aa` | Task 3: Classification | Atom-JEPA, freeze encoder for 5 epochs, V100 | 0 | Macro MCC 0.2620 | 1 | Unfrozen at epoch 6 of 20. |
| 2026-11-19 | Hinrik | `c35b6aa` | Task 3: Classification | Atom-JEPA, freeze encoder for 10 epochs, V100 | 0 | Macro MCC 0.2538 | 1 | Unfrozen at epoch 11 of 20. |
| 2026-11-19 | Hinrik | `c35b6aa` | Task 3: Regression | Atom-JEPA, freeze encoder for 5 epochs, V100 | 0 | Macro ST-RAE 0.6923 | 1 | Unfrozen at epoch 6 of 20. |
| 2026-11-19 | Hinrik | `c35b6aa` | Task 3: Regression | Atom-JEPA, freeze encoder for 10 epochs, V100 | 0 | Macro ST-RAE 0.6977 | 1 | Unfrozen at epoch 11 of 20. |

### Encoder learning rate
| Date | Who ran | Commit hash | Task | Model / settings | Seed(s) | Val score (if multiple runs then range) | #Runs | Comment |
|------|-----|--------|------|------------------|-------|-----------|------|------|
| 2026-11-18 | Hinrik | `0efcae6` | Task 3: Classification | Atom-JEPA, encoder LR `3e-6`, V100 | 0 | Macro MCC 0.2895 | 1 | Initial comparison of fine-tuning settings using seed 0. |
| 2026-11-18 | Hinrik | `0efcae6` | Task 3: Regression | Atom-JEPA, encoder LR `3e-6`, V100 | 0 | Macro ST-RAE 0.7106 | 1 | Initial comparison of fine-tuning settings using seed 0. |
| 2026-11-18 | Hinrik | `0efcae6` | Task 3: Classification | Atom-JEPA, encoder LR `5.5e-6`, V100 | 0 | Macro MCC 0.3129 | 1 | Exploring an intermediate LR on seed 0. |
| 2026-11-18 | Hinrik | `0efcae6` | Task 3: Classification | Atom-JEPA, encoder LR `3e-6`, V100 | 42–44 | Macro MCC mean 0.2916 (range 0.2622–0.3261) | 3 | Follow-up on the seed-0 LR sweep. |
| 2026-11-19 | Hinrik | `0efcae6` | Task 3: Classification | Atom-JEPA, encoder LR `5.5e-6`, V100 | 42–44 | Macro MCC mean 0.2815 (range 0.2665–0.2892) | 3 | Follow-up on the seed-0 LR sweep. |
| 2026-11-30 | Hinrik | `c35b6aa` | Task 3: Classification | Atom-JEPA, encoder LR `3e-5`, V100 | 0 | Macro MCC 0.2469 | 1 | Exploring higher LR on seed 0. |
| 2026-11-30 | Hinrik | `c35b6aa` | Task 3: Regression | Atom-JEPA, encoder LR `3e-5`, V100 | 0 | Macro ST-RAE 0.6852 | 1 | Exploring a higher LR on seed 0. |
| 2026-11-30 | Hinrik | `c35b6aa` | Task 3: Regression | Atom-JEPA, encoder LR `3e-5`, V100 | 42–44 | Macro ST-RAE mean 0.7036 (range 0.6954-0.7136) | 3 | Follow-up on the seed-0 LR exploration.|
| 2026-12-01 | Hinrik | `0efcae6` | Task 3: Regression | Atom-JEPA, encoder LR `5.5e-6`, V100 | 0 | Macro ST-RAE 0.7008 | 1 | Exploring an intermediate LR on seed 0. |

### Additional training data
| Date | Who ran | Commit hash | Task | Model / settings | Seed(s) | Val score (if multiple runs then range) | #Runs | Comment |
|------|-----|--------|------|------------------|-------|-----------|------|------|
| 2026-11-17 | Sindri | `202cd86` | Task 3: Regression | Atom-JEPA, surrogate data, V100 | 0 | Macro ST-RAE 0.7300 | 1 | Novartis model-predicted surrogate data does clearly worse when simply added as training data. |
| 2026-11-17 | Sindri | `c53b8de` | Task 3: Regression | Atom-JEPA, pubchem data, V100 | 0 | Macro ST-RAE 0.6951 | 1 | Pubchem additional does not beat the mean of the baseline. |
| 2026-11-19 | Sindri | `f6504f2` | Task 3: Regression and classification | Atom-JEPA, joint head, V100 | 0 | Macro ST-RAE 0.7080, Macro MCC 0.3575 | 1 | Regression overfits, doesnt beat mean of baseline, classification is above the baseline. Regression and classification came from different best epoch |
| 2026-11-23 | Sindri | `a7ee2fa` | Task 3: Regression and classification | Atom-JEPA, joint head, 40 epochs, V100 | 0 | Macro ST-RAE 0.7119, Macro MCC 0.3923 | 1 | Regression doesn't beat baseline but classification well above. Regression and classification came from different best epoch |
| 2026-11-23 | Sindri | `a7ee2fa` | Task 3: Regression and classification | Atom-JEPA, joint head, weighted BCE and hinge loss, V100 | 0 | Macro ST-RAE 0.7103, Macro MCC 0.2892 | 1 | Regression doesn't beat baseline, close to worst baseline seed. Classification within range of baseline, above mean. Regression and classification came from different best epoch |
| 2026-11-29 | Sindri | `7c1faed` | Task 3: Regression and classification | Atom-JEPA, joint head, V100 | 42-44 | Macro ST-RAE 0.7043-0.7112, Macro MCC 0.2476-0.3270 | 3 | Mean ST-RAE: 0.7089, mean MCC: 0.2984. Regression and classification came from different best epoch |


### Modified loss functions
| Date | Who ran | Commit hash | Task | Model / settings | Seed(s) | Val score (if multiple runs then range) | #Runs | Comment |
|------|-----|--------|------|------------------|-------|-----------|------|------|
| 2026-11-23 | Sindri | `a7ee2fa` | Task 3: Classification | Atom-JEPA, weighted BCE, V100 | 0 | Macro MCC 0.2600 | 1 | In the range of the baseline, slightly below the mean. |
| 2026-11-23 | Sindri | `a7ee2fa` | Task 3: Regression | Atom-JEPA, hinge loss, V100 | 0 | Macro ST-RAE 0.6797 | 1 | The lower end of the baseline runs. |
| 2026-11-29 | Sindri | `7c1faed` | Task 3: Regression | Atom-JEPA, hinge loss, V100 | 42-44 | Macro ST-RAE 0.6818-0.6946 | 3 | mean 0.6862 |


### Combined routes
| Date | Who ran | Commit hash | Task | Model / settings | Seed(s) | Val score (if multiple runs then range) | #Runs | Comment |
|------|-----|--------|------|------------------|-------|-----------|------|------|
| 2026-11-30 | Sindri | `4240b76` | Task 3: Regression and classification | Atom-JEPA, multitask learning, encoder learning rate 3e-6, 40 epochs, V100 | 42-44 | Macro ST-RAE 0.7008-0.7171, Macro MCC 0.3021-0.3534 | 3 | ST-RAE mean: 0.7102, MCC mean: 0.3304 |


### Ensemble
| Date | Who ran | Commit hash | Task | Model / settings | Seed(s) | Val score (if multiple runs then range) | #Runs | Comment |
|------|-----|--------|------|------------------|-------|-----------|------|------|
| 2026-12-03 | Sindri | `2dbe3a5` | Task 6: Regression | Regression ensemble  | 42 | Macro ST-RAE 0.6519| 1 | Seems best reg. Ensemble is average over the best model picked for the baseline, Atom-JEPA and ChemBerta-2 |
| 2026-12-03 | Sindri | `2dbe3a5` | Task 6: Classification  | Classification ensemble  | 42 | Macro MCC 0.3608| 1 | Seems best class. Ensemble is average over the best model picked for the baseline, Atom-JEPA and ChemBerta-2 |
