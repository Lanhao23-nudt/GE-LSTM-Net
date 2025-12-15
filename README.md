# GE-LSTM-Net

## File and folder contents
**DE_Feature_4s.py and DE_Feature_4s_MMV.py**: Code for preprocessing, generating the samples after extracting the differential entropy (DE) features.

**label_8s.py and label_4s_MMV.py**: Code for the label generation.

**GE_LSTM_Net.py and GE_LSTM_Net_MMV.py**: Code for the proposed model for SEED-VIG dataset and MMV dataset, respectively.

**model_train.py and model_train_MMV.py**: Code for the main function.

**toolbox.py**: Code for some additional functions.

## Requirements
The Torch version and other related dependencies used by the project are as shown in the requirements.txt file, but other versions are often compatible as well.

## Reproduction
**Step 1**: Download the SEED-VIG and MMV dataset.

**Step 2**: Create a virtual environment that includes the packages specified in requirements.

**Step 3**: Run DE_Feature_4s.py or DE_Feature_4s_MMV for EEG samples generating.

**Step 4**: Run label_8s.py or label_4s_MMV.py for labels generating.

**Step 5**: Run model_train.py and model_train_MMV.py for training and testing.
