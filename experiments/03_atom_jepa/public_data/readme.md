# Pubchem data
## How to reproduce the data

The data is already saved in this folder. This is just a guide on how one would reproduce it. 

1. Download it with `curl -o experiments/03_atom_jepa/public_data/aid410_cyp1a2.csv   "https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/410/CSV"
` 
2. run experiments/03_atom_jepa/public_data/prepare_pubchem_data.sh



The data only has regression labels for CYP1A2

It should be noted that duplicates in canonical smiles between the pubchem data and val/test were removed to avoid leakage. Duplicates to train were also removed on the basis that we trust the original data better and test on data similar to it. Output from preparation script:

`Original pubchem data has 4176 rows after dropping NAs`

`It has 4176 unique canonical SMILES`

`after removing duplicates with data/regression/val.csv it has 4169 rows`

`after removing duplicates with data/regression/val.csv and data/regression/test.csv it has 4159 rows`

`after removing duplicates with data/regression/val.csv, data/regression/test.csv and data/regression/train.csv it has 4120 rows`

the final file has 4078 molecules, 42 omitted due to conformer failures

## Investigation of the pubchem data



| ****                                   | **CYP1A2_pIC50_direct_inhibition** | **CYP2C9_pIC50_direct_inhibition** | **CYP2D6_pIC50_direct_inhibition** | **CYP3A4_pIC50_direct_inhibition** |
|----------------------------------------|------------------------------------|------------------------------------|------------------------------------|------------------------------------|
| **mean_pubchem**                       | 5.435                              |                                    |                                    |                                    |
| **std_pubchem**                        | 0.69                               |                                    |                                    |                                    |
| **n_pubchem**                          | 4176                               | 0                                  | 0                                  | 0                                  |
| **mean_training**                      | 4.991                              | 4.575                              | 4.784                              | 4.11                               |
| **std_training**                       | 1.023                              | 0.766                              | 0.897                              | 1.084                              |
| **n_train**                            | 973                                | 877                                | 1041                               | 1624                               |
| **n_overlap**                          | 22                                 | 0                                  | 0                                  | 0                                  |
| **mean signed diff (train-pubchem)** | -0.749                             |                                    |                                    |                                    |
| **mean abs diff**                      | 0.808                              |                                    |                                    |                                    |
| **max_abs_diff**                       | 1.903                              |                                    |                                    |                                    |
Table: from unfiltered_pubchem_mean_std_investigation.csv, the lower part of the table (n_overlap and below) compares labels for molecules that have the same canonical smiles representation. 

![boxplot figure](boxplot_comparison.png)

figure: generated with prepare_pubchem_data.py, only CYP1A2 in pubchem data

We generated some statistics to compare our original training (training data from here on) data to the pubchem data. We also generated a figure with 1 boxplot to compare the distribution between of the training data with the pubchem data. 

### Findings from statistics and figure
- We still have a difference of mean, we know here that they dont produce a value for molecules that are inactive (have a higher IC50 (lower pIC50) than some threshhold)(https://pubchem.ncbi.nlm.nih.gov/bioassay/410#section=Description) which is likely the reason the pubchem data has a higher mean
- The std deviations are closer between the training and pubchem than between the surrogate and training
- We still have a difference in overlapping molecules


### Prediction for training with pubchem data
This data is experimental, so it is real, it is however also deviating from our training data. It can be seen especially in the deviation between the labels for the overlapping molecules between the training and pubchem data. Nevertheless we are inclined to believe that this data is better than the surrogate because it is real, the distribution seems to be closer to our training distribution (however shifted up because of lack of molecules that have low pIC50 values).

We predict that this dataset helps our training, at least for CYP1A2, it could harm the others as they are now more underrepresented in training. 

## Source
paper that pointed to data: [Fluetsch et al., Deep Learning Models Compared to Experimental Variability for the Prediction of CYP3A4 Time-Dependent Inhibition, Chem. Res. Toxicol. 37(4):549–560, 2024.](https://doi.org/10.1021/acs.chemrestox.3c00305)

data: [410, p450-cyp1a2, NCGC, human cytochrome P450 1A2,](https://pubchem.ncbi.nlm.nih.gov/bioassay/410)