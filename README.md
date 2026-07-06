# Human Activity Recognition

## Overview
This project demonstrates a human activity recognition (HAR) model trained on sensor-based activity measurements. It classifies physical activities from wearable sensor features.

## Dataset
- `human_activity_train.csv`
- `human_activity_test.csv`
- Features are sensor measurements, and labels are activity categories such as walking, sitting, and standing.

## What I built
- Loading and inspecting the train/test datasets
- Standard scaling for sensor features
- Label encoding for the activity target
- A deep neural network for multiclass classification
- Class weighting to reduce bias toward dominant activity classes
- Evaluation with accuracy, confusion matrix, and classification report

## Key methods
- `LabelEncoder` for target encoding
- `StandardScaler` for feature scaling
- `sparse_categorical_crossentropy` for multiclass training
- `EarlyStopping` and `ReduceLROnPlateau`

## Results
- The notebook trains a model and evaluates it on the test set.
- It reports accuracy and per-class performance.
- Update this section with exact metrics from the training run after execution.

## Usage
1. Open `human_activity_model.ipynb`
2. Run the notebook sequentially
3. Install dependencies with:
   ```bash
   pip install pandas numpy matplotlib scikit-learn tensorflow
   ```

## Lessons learned
- Multiclass classification differs from binary problems in label encoding and loss choice
- Balanced training can improve recognition across all activities
- Confusion matrices reveal which activities are most frequently confused

## Future work
- Add feature selection or dimensionality reduction
- Compare the neural network to simple classifiers like Random Forest
- Improve preprocessing for subject-specific variation
