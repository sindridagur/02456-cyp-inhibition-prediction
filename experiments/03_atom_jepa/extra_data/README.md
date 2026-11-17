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


## Investigation of the surrogate data


## Source
[Fluetsch et al., Deep Learning Models Compared to Experimental Variability for the Prediction of CYP3A4 Time-Dependent Inhibition, Chem. Res. Toxicol. 37(4):549–560, 2024.](https://doi.org/10.1021/acs.chemrestox.3c00305)