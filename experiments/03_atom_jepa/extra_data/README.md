# Surrogate data
## How to reproduce the data

The data is already saved in this folder. This is just a guide on how one would reproduce it. 

1. Download it from [10.1021/acs.chemrestox.3c00305](https://doi.org/10.1021/acs.chemrestox.3c00305)
    - It is under "supporting information" and shows up as sifile2- xlsx file (downloads as tx3c00305_si_002.xlsx)
2. Remove columns G to AT (make sure source column is kept) and column A
3. The columns left should be Structure, log_kobs, pIC50_CYP3A4, pIC50_CYP2C9, pIC50_CYP2D6, Source
4. The file should have 16374 rows (16373 values per column)
5. Save as CSV UTF-8, filename novartis_surrogate.csv

It should be noted that the labels are model predictions and not measurements. 


It should be noted that for this initial analysis of the usefulness of the surrogate data, only regression labels were used as the units of the time dependent interaction is a boolean in the original data and a growth rate in the surrogate data. Further investigation in this could maybe provide a relationship between the 2 but it was not done as a start. 

## Investigation of the surrogate data



|                        | **CYP1A2_pIC50_direct_inhibition** | **CYP2C9_pIC50_direct_inhibition** | **CYP2D6_pIC50_direct_inhibition** | **CYP3A4_pIC50_direct_inhibition** |
|------------------------|------------------------------------|------------------------------------|------------------------------------|------------------------------------|
| **mean_surrogate**     |                                    | 4.805315538724652                  | 4.853697593452236                  | 4.986352430979721                  |
| **std_surrogate**      |                                    | 0.22515173145286513                | 0.3289188710180027                 | 0.39445775990123216                |
| **n_surrogate**        |                                    | 16372.0                            | 16372.0                            | 16372.0                            |
| **mean_training**      | 4.991397908693731                  | 4.574635788199544                  | 4.7836818242814605                 | 4.110022796817118                  |
| **std_training**       | 1.0234250532186246                 | 0.765785127856224                  | 0.8972747084772803                 | 1.084415914714786                  |
| **n_train**            | 973                                | 877                                | 1041                               | 1624                               |
| **n_overlap**          | 0                                  | 24                                 | 48                                 | 33                                 |
| **mean diff** (train-surrogate)          |                                    | -0.40477264537499985               | -0.31430638810416645               | -1.326775300727273                 |
| **mean absolute diff** |                                    | 0.7689999436249999                 | 0.5197707290624999                 | 1.3930002905454546                 |
| **max_abs_diff**       |                                    | 2.5540366850000003                 | 2.7009159899999995                 | 3.0651675369999998                 |
Table: from unfiltered_surrogate_mean_std_investigation.csv, the lower part of the table (n_overlap and below) compares labels for molecules that have the same canonical smiles representation. 

![boxplot figure](boxplot_comparison.png)
figure: generated with prepare_extra_data.py

We generated some statistics to compare our original training (training data from here on) data to the surrogate data. We also generated a figure with 3 boxplots to compare the distributions between of the training data with the surrogate data. 

### Findings from statistics and figure
- The distributions vary seem to vary a lot, the std deviation is far smaller for the surrogate data, also seen in the box plots.
- there is also a noticable difference between the training and surrogate data means, surrogate mean being higher in all cases but of varying scale.
- The lower part of the table shows that there are a handful of entries that overlap(have the same canonical SMILES representation) in the 2 datasets, overall there seems to be a large unsymmetrical difference between the training labels and the surrogate labels for these overlapping entries. 

### Implication for training with surrogate
The above points seem to indicate that the 2 datasets are not from the same data-generation mechanism and doubt should be had on whether the surrogate training data can help us achieve a better model. 


## Source
[Fluetsch et al., Deep Learning Models Compared to Experimental Variability for the Prediction of CYP3A4 Time-Dependent Inhibition, Chem. Res. Toxicol. 37(4):549–560, 2024.](https://doi.org/10.1021/acs.chemrestox.3c00305)