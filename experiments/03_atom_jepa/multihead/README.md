# Multitask-learning (multihead)

While thinking about how to best incorporate the surrogate data I thought that it would be a good idea to add the surrogate data about TDI as another output of the readout head to try to induce some gains by multitask-learning. However then I realized that we haven't tried to do this with our own data, e.g. combining regression and classification into one task. This sounded like a better idea as we would be training on more data/tasks and we know that the data is good as we are tested on it.

Now the first run suggested some improvement in classification but no improvement over the atom_jepa baseline in regression. In classification however it looked like we had one lucky epoch where the MCC was substantially higher than the other epochs. It nonetheless looked like the epochs around the lucky one were also better than the baseline, just not that good. It didn't seem to help regression and the model started overfitting regression. We wanted to see if the classification gain was real so we launched 2 more seeds for the multihead.

## Preparing the data

`prepare_multihead_data.py` was run to prepare the data for the run, it takes the csv files for training, validation and testing for regression and classification and performs an outer merge. 

## Finetuning
Small changes were made to the finetuning script, the error was adjusted for the task. It also saves both the best regression and classification epoch. 