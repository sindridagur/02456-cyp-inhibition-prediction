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


It should be noted that for this initial analysis of the usefulness of the surrogate data, only regression labels were used as the units of the time dependent interaction is a boolean in the original data and a rate constant (that describes how fast the enzymes "die") in the surrogate data. Further investigation in this could maybe provide a relationship between the 2 but it was not done as a start. 

It should be noted that duplicates in canonical smiles between the surrogate and val/test were removed to avoid leakage. Duplicates to train were also removed on the basis that we trust the original data better and test on data similar to it. Output from preparation script:

`Original surrogate data has 16372 rows after dropping NAs`

`It has 16372 unique canonical SMILES`

`after removing duplicates with data/regression/val.csv it has 16355 rows`

`after removing duplicates with data/regression/val.csv and data/regression/test.csv it has 16339 rows`

`after removing duplicates with data/regression/val.csv, data/regression/test.csv and data/regression/train.csv it has 16241 rows`

## Investigation of the novartis surrogate data



|                                        | **CYP1A2_pIC50_direct_inhibition** | **CYP2C9_pIC50_direct_inhibition** | **CYP2D6_pIC50_direct_inhibition** | **CYP3A4_pIC50_direct_inhibition** |
|----------------------------------------|------------------------------------|------------------------------------|------------------------------------|------------------------------------|
| **mean_surrogate**                     |                                    | 4.805                              | 4.854                              | 4.986                              |
| **std_surrogate**                      |                                    | 0.225                              | 0.329                              | 0.394                              |
| **n_surrogate**                        | 0                                  | 16372                              | 16372                              | 16372                              |
| **mean_training**                      | 4.991                              | 4.575                              | 4.784                              | 4.11                               |
| **std_training**                       | 1.023                              | 0.766                              | 0.897                              | 1.084                              |
| **n_train**                            | 973                                | 877                                | 1041                               | 1624                               |
| **n_overlap**                          | 0                                  | 24                                 | 48                                 | 33                                 |
| **mean signed diff (train-surrogate)** |                                    | -0.405                             | -0.314                             | -1.327                             |
| **mean abs diff**                      |                                    | 0.769                              | 0.52                               | 1.393                              |
| **max_abs_diff**                       |                                    | 2.554                              | 2.701                              | 3.065                              |


Table: from unfiltered_surrogate_mean_std_investigation.csv, the lower part of the table (n_overlap and below) compares labels for molecules that have the same canonical smiles representation. 

![boxplot figure](boxplot_comparison.png)

figure: generated with prepare_extra_data.py, CYP1A2 not in surrogate data

We generated some statistics to compare our original training (training data from here on) data to the surrogate data. We also generated a figure with 3 boxplots to compare the distributions between of the training data with the surrogate data. 

### Findings from statistics and figure
- The distributions vary seem to vary a lot, the std deviation is far smaller for the surrogate data, also seen in the box plots.
- there is also a noticable difference between the training and surrogate data means, surrogate mean being higher in all cases but of varying scale.
- The lower part of the table shows that there are a handful of entries that overlap(have the same canonical SMILES representation) in the 2 datasets, overall there seems to be a large unsymmetrical difference between the training labels and the surrogate labels for these overlapping entries. 

### Findings from paper
The model was trained with the primary objective of time dependent inhibition for CYP3A4 with auxilliary task of predicting reversible inhibition of CYP2C9, CYP2D6 and CYP3A4. It notes that they tried using public data in addition to confidential data to train the auxilliary tasks (but it didn't help so it is not a part of the final model) so we want to investigate if we can get ahold of and use that public data. Novartis notes that they didn't benefit from the additional public data for their primary task of classification of log kobs into 3 bins (but a slight improvement on regression log kobs) they had more data to begin with (45.000 TDI observations for the primary task) than our 877-1624 data points so it could be interesting to investigate. 

### Implication for training with surrogate
The above points seem to indicate that the 2 datasets are not from the same data-generation mechanism and doubt should be had on whether the surrogate training data can help us achieve a better model. 

### Prediction for training with novartis model-prediction surrogate
No impact at best, distribution shift will probably make val perform worse for CYP2C9, CYP2D6 and CYP3A4 and as there are no labels for CYP1A2 but we will add more training example for the others, we expect that it could drown out the signal from the 973 training points.  

## Source
[Fluetsch et al., Deep Learning Models Compared to Experimental Variability for the Prediction of CYP3A4 Time-Dependent Inhibition, Chem. Res. Toxicol. 37(4):549–560, 2024.](https://doi.org/10.1021/acs.chemrestox.3c00305)