# Boosting for Imbalanced Datasets with XGBoost

## Objective
To improve classification performance on an imbalanced dataset using boosting techniques.

## Dataset
Spam email dataset (spam.csv) containing spam and ham messages.
The dataset is highly imbalanced.

## Methodology
1. Data preprocessing and label encoding
2. Text vectorization using TF-IDF
3. Handling class imbalance using SMOTE
4. Training XGBoost classifier with tuned hyperparameters
5. Evaluation using Precision-Recall curve and ROC-AUC score

## Results
The XGBoost model achieved high accuracy and ROC-AUC score, showing improved performance on the minority class.

## Tools Used
Python, Pandas, Scikit-learn, XGBoost, Imbalanced-learn, Matplotlib
