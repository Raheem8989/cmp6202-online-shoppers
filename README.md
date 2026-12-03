# CMP6202 – Predicting Online Shopper Purchasing Intention

Supervised binary classification project for CMP6202 Artificial Intelligence and Machine Learning (2026–27).
The goal is to predict whether an online shopping session ends in a purchase (`Revenue`) from session behaviour data.
**Logistic Regression** and **Random Forest** are compared.

## Dataset

- **Name:** Online Shoppers Purchasing Intention Dataset
- **Creators:** C. Sakar and Y. Kastro (2018)
- **Source:** UCI Machine Learning Repository – https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
- **DOI:** https://doi.org/10.24432/C5F88Q
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Size:** 12,330 rows × 18 columns (17 features + target); 12,205 rows after removing 125 exact duplicates
- **Raw file:** `data/online_shoppers_intention.csv` (unchanged copy of the original CSV)

## Repository structure

```
├── CMP6202_Online_Shoppers_Classification.ipynb   # annotated notebook (all code, outputs included)
├── notebook_src.py                                 # same notebook as a plain Python script (jupytext percent format)
├── data/online_shoppers_intention.csv              # raw dataset
├── figures/                                        # all charts used in the report (created by the notebook)
├── results/                                        # metric tables as CSV/JSON (created by the notebook)
├── requirements.txt
└── README.md
```

## How to run

1. Install Python 3.10 or later.
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open and run the notebook from top to bottom:
   ```bash
   jupyter notebook CMP6202_Online_Shoppers_Classification.ipynb
   ```
   or run it headless:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace CMP6202_Online_Shoppers_Classification.ipynb
   ```
   or run the script version:
   ```bash
   python notebook_src.py
   ```

A full run takes about 4 minutes on a laptop (most of it is the Random Forest grid search).
All randomness uses `RANDOM_STATE = 42`, so results are reproducible.

## Method summary

1. Data checks (types, missing values, duplicates, class balance) and removal of 125 duplicate rows.
2. Stratified 80/20 train/test split **before** EDA and preprocessing, to prevent data leakage.
3. EDA on the training set only (class balance, distributions, group comparisons, purchase rate by month/visitor type, correlation).
4. Preprocessing in a scikit-learn `Pipeline`: `log1p` + standard scaling for numerical features, one-hot encoding for categorical features.
5. Hyperparameter tuning of both models with 5-fold stratified `GridSearchCV`, optimising F1.
6. Evaluation on the unseen test set: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrices, ROC/PR curves.
7. Feature influence (LR coefficients, RF permutation importance) and decision-threshold tuning as a further improvement.

## Headline test-set results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Baseline (majority class) | 0.844 | 0.000 | 0.000 | 0.000 | 0.500 | 0.157 |
| Logistic Regression | 0.880 | 0.584 | 0.801 | 0.676 | 0.925 | 0.680 |
| Random Forest | 0.884 | 0.600 | 0.775 | 0.677 | 0.930 | 0.727 |
| Random Forest (threshold 0.57) | 0.896 | 0.651 | 0.728 | 0.687 | 0.930 | 0.727 |

## References

Sakar, C. and Kastro, Y. (2018) *Online Shoppers Purchasing Intention Dataset* [Dataset]. UCI Machine Learning Repository. Available at: https://doi.org/10.24432/C5F88Q.

Sakar, C.O., Polat, S.O., Katircioglu, M. and Kastro, Y. (2019) 'Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks', *Neural Computing and Applications*, 31, pp. 6893–6908. doi: 10.1007/s00521-018-3523-0.
