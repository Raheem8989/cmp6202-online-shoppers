# %% [markdown]
# # CMP6202 – Predicting Online Shopper Purchasing Intention
#
# **Task:** supervised binary classification – predict whether an online shopping session ends in a purchase (`Revenue`).
#
# **Dataset:** Online Shoppers Purchasing Intention Dataset (Sakar and Kastro, 2018), UCI Machine Learning Repository,
# DOI 10.24432/C5F88Q, licensed under Creative Commons Attribution 4.0 International (CC BY 4.0).
#
# **Algorithms compared:** Logistic Regression and Random Forest (with a majority-class baseline for reference).
#
# Run the notebook from top to bottom. All randomness is controlled by `RANDOM_STATE`, so results are reproducible.
# Figures are saved to `figures/` and metric tables to `results/`.

# %%
# ---- Imports ----
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42          # fixed seed for reproducibility
# Use the local copy if it exists (running from the repo folder); otherwise (e.g. Google Colab)
# load the same raw CSV from the project's public GitHub repository.
LOCAL_PATH = "data/online_shoppers_intention.csv"
GITHUB_PATH = ("https://raw.githubusercontent.com/Raheem8989/cmp6202-online-shoppers/"
               "main/data/online_shoppers_intention.csv")
DATA_PATH = LOCAL_PATH if os.path.exists(LOCAL_PATH) else GITHUB_PATH
print("Loading data from:", DATA_PATH)
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
print("pandas", pd.__version__, "| scikit-learn", sklearn.__version__)

# %% [markdown]
# ## 1. Load and inspect the data
# First we check the size of the dataset, the data type of every column, summary statistics,
# missing values, duplicate rows and the balance of the target classes.

# %%
df = pd.read_csv(DATA_PATH)
print("Shape (rows, columns):", df.shape)
df.head()

# %%
# Data type of each column (used for the dataset description in report section 1.1)
df.dtypes.to_frame("dtype")

# %%
# Summary statistics of the numerical columns
summary = df.describe().T.round(3)
summary.to_csv("results/summary_statistics.csv")
summary

# %%
# Data quality checks
print("Missing values in total:", int(df.isnull().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))
print("\nTarget class counts:\n", df["Revenue"].value_counts())
print("\nTarget class proportions:\n", df["Revenue"].value_counts(normalize=True).round(4))

# %% [markdown]
# **Observations.** There are no missing values. There are a small number of exact duplicate rows.
# The target is imbalanced: only around 15% of sessions end in a purchase. This means accuracy alone
# would be misleading (a model predicting "no purchase" every time would score about 85%), so precision,
# recall, F1-score and ROC-AUC/PR-AUC are used for evaluation.

# %% [markdown]
# ## 2. Cleaning
# * Exact duplicate rows are removed **before** splitting. If a duplicate appeared in both the training and test sets,
#   the model would be tested on a row it had already seen, which is a form of data leakage.
# * `Weekend` and `Revenue` are stored as booleans; they are converted to 0/1 integers.
# * `OperatingSystems`, `Browser`, `Region` and `TrafficType` are stored as integers but are actually **category codes**
#   (e.g. Region 3 is not "bigger" than Region 1), so they are treated as categorical features.

# %%
n_before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Removed {n_before - len(df)} duplicate rows -> {len(df)} rows remain")

df["Weekend"] = df["Weekend"].astype(int)
df["Revenue"] = df["Revenue"].astype(int)

TARGET = "Revenue"
numeric_features = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
                    "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates",
                    "PageValues", "SpecialDay"]
categorical_features = ["Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType"]
binary_features = ["Weekend"]
features = numeric_features + categorical_features + binary_features
print("Number of input features:", len(features))
print("Class proportions after cleaning:\n", df[TARGET].value_counts(normalize=True).round(4))

# %% [markdown]
# ## 3. Train/test split (done before EDA)
# The data is split 80% training / 20% test **before** exploratory analysis and preprocessing.
# All EDA below uses the training set only, and every preprocessing step (scaling, encoding) is fitted on
# the training data only, inside a scikit-learn `Pipeline`. This stops information from the test set leaking
# into decisions about the model. `stratify=y` keeps the ~15% purchase rate the same in both sets.

# %%
X = df[features]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
print("Training set:", X_train.shape, "| Test set:", X_test.shape)
print("Purchase rate – train: %.4f, test: %.4f" % (y_train.mean(), y_test.mean()))

train_df = X_train.assign(Revenue=y_train.values)   # training data only, used for EDA

# %% [markdown]
# ## 4. Exploratory Data Analysis (training set only)
# Questions investigated:
# 1. How imbalanced is the target?
# 2. How are the numerical behaviour features distributed (skew, outliers)?
# 3. Do purchasing sessions differ from non-purchasing sessions on key behaviour features?
# 4. Does the purchase rate vary by month and visitor type?
# 5. Which numerical features are strongly correlated with each other and with the target?

# %%
# Q1 – class balance
fig, ax = plt.subplots(figsize=(5, 3.5))
counts = train_df["Revenue"].value_counts().sort_index()
ax.bar(["No purchase (0)", "Purchase (1)"], counts.values, color=["#8da0cb", "#fc8d62"])
for i, v in enumerate(counts.values):
    ax.text(i, v + 80, f"{v} ({v / counts.sum():.1%})", ha="center")
ax.set_ylabel("Number of sessions")
ax.set_title("Target class balance (training set)")
plt.tight_layout(); plt.savefig("figures/fig1_class_balance.png"); plt.show()

# %%
# Q2 – distributions of numerical features
fig, axes = plt.subplots(2, 5, figsize=(16, 6))
for ax, col in zip(axes.ravel(), numeric_features):
    ax.hist(train_df[col], bins=40, color="#66c2a5")
    ax.set_title(col, fontsize=9)
    ax.set_ylabel("Count", fontsize=8)
fig.suptitle("Distributions of numerical features (training set)")
plt.tight_layout(); plt.savefig("figures/fig2_numeric_distributions.png"); plt.show()

skewness = train_df[numeric_features].skew().sort_values(ascending=False).round(2)
skewness.to_csv("results/skewness.csv")
print("Skewness of numerical features:\n", skewness)
print("\nShare of sessions with PageValues == 0: %.3f" % (train_df["PageValues"] == 0).mean())

# %%
# Q3 – key behaviour features by outcome (log scale because the data is heavily right-skewed)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, ["PageValues", "ProductRelated_Duration", "ExitRates"]):
    sns.boxplot(data=train_df, x="Revenue", y=np.log1p(train_df[col]), ax=ax,
                hue="Revenue", palette=["#8da0cb", "#fc8d62"], legend=False)
    ax.set_xticks([0, 1], ["No purchase", "Purchase"])
    ax.set_xlabel(""); ax.set_ylabel(f"log(1 + {col})")
    ax.set_title(col)
fig.suptitle("Behaviour features by outcome (training set)")
plt.tight_layout(); plt.savefig("figures/fig3_boxplots_by_revenue.png"); plt.show()

group_means = train_df.groupby("Revenue")[numeric_features].mean().T.round(3)
group_means.columns = ["Mean (no purchase)", "Mean (purchase)"]
group_means.to_csv("results/group_means.csv")
group_means

# %%
# Q4 – purchase rate by month and by visitor type
month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
by_month = train_df.groupby("Month")["Revenue"].agg(["mean", "count"]).reindex(month_order)
by_visitor = train_df.groupby("VisitorType")["Revenue"].agg(["mean", "count"])

fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2.2, 1]})
axes[0].bar(by_month.index, by_month["mean"], color="#66c2a5")
axes[0].set_ylabel("Purchase rate"); axes[0].set_title("By month")
for i, (r, n) in enumerate(zip(by_month["mean"], by_month["count"])):
    axes[0].text(i, r + 0.005, f"n={n}", ha="center", fontsize=8)
axes[1].bar(by_visitor.index, by_visitor["mean"], color="#e78ac3")
axes[1].set_title("By visitor type"); axes[1].tick_params(axis="x", labelsize=8)
fig.suptitle("Purchase rate by month and visitor type (training set)")
plt.tight_layout(); plt.savefig("figures/fig4_rate_by_month_visitor.png"); plt.show()
by_month.round(3).to_csv("results/rate_by_month.csv"); by_visitor.round(3).to_csv("results/rate_by_visitor.csv")
print(by_month.round(3)); print(by_visitor.round(3))

# %%
# Q5 – correlation heatmap (numerical features + target)
corr = train_df[numeric_features + ["Weekend", "Revenue"]].corr()
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7})
ax.set_title("Correlation matrix (training set)")
plt.tight_layout(); plt.savefig("figures/fig5_correlation.png"); plt.show()
target_corr = corr["Revenue"].drop("Revenue").sort_values(ascending=False).round(3)
target_corr.to_csv("results/target_correlation.csv")
print("Correlation with Revenue:\n", target_corr)
print("\nBounceRates vs ExitRates: %.3f" % corr.loc["BounceRates", "ExitRates"])
print("ProductRelated vs ProductRelated_Duration: %.3f" % corr.loc["ProductRelated", "ProductRelated_Duration"])

# %% [markdown]
# ## 5. Preprocessing pipeline
# * **Numerical features:** `log1p` transform to reduce the strong right skew found in EDA, then `StandardScaler`.
#   Scaling matters for Logistic Regression (it is sensitive to feature scale); it makes no difference to Random Forest
#   but keeping a single shared pipeline means both models see exactly the same inputs.
# * **Categorical features:** one-hot encoding. `handle_unknown="ignore"` means a category that only appears in the
#   test data does not crash the model.
# * **Weekend:** already 0/1, passed through unchanged.
#
# Because the preprocessor is inside the `Pipeline`, during cross-validation it is re-fitted on each training fold only.

# %%
def make_preprocessor():
    numeric_pipe = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ("bin", "passthrough", binary_features),
    ])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}

# %% [markdown]
# ## 6. Model development with cross-validated hyperparameter tuning
# Both models are tuned with `GridSearchCV` using 5-fold stratified cross-validation on the **training set only**.
# The tuning objective is **F1-score** for the purchase class, because it balances precision and recall and is
# not inflated by the majority class.
#
# ### 6.0 Baseline
# A majority-class `DummyClassifier` shows what "doing nothing useful" scores.

# %%
baseline = Pipeline([("prep", make_preprocessor()), ("model", DummyClassifier(strategy="most_frequent"))])
base_cv = cross_validate(baseline, X_train, y_train, cv=cv, scoring=SCORING)
print({k.replace("test_", ""): round(v.mean(), 4) for k, v in base_cv.items() if k.startswith("test_")})

# %% [markdown]
# ### 6.1 Logistic Regression
# A linear, interpretable model. `C` controls regularisation strength (smaller = stronger), and
# `class_weight="balanced"` up-weights the rare purchase class.

# %%
lr_pipe = Pipeline([("prep", make_preprocessor()),
                    ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))])
lr_grid = {"model__C": [0.01, 0.1, 1, 10],
           "model__class_weight": [None, "balanced"]}
lr_search = GridSearchCV(lr_pipe, lr_grid, scoring="f1", cv=cv, n_jobs=-1, return_train_score=True)
lr_search.fit(X_train, y_train)
print("Best LR params:", lr_search.best_params_, "| best CV F1: %.4f" % lr_search.best_score_)
lr_results = pd.DataFrame(lr_search.cv_results_)[
    ["param_model__C", "param_model__class_weight", "mean_train_score", "mean_test_score", "std_test_score"]
].sort_values("mean_test_score", ascending=False).round(4)
lr_results.to_csv("results/lr_grid_results.csv", index=False)
lr_results

# %% [markdown]
# ### 6.2 Random Forest
# An ensemble of decision trees trained on bootstrap samples. It captures non-linear effects and interactions
# (e.g. PageValues × Month) that Logistic Regression cannot. `max_depth` and `min_samples_leaf` limit overfitting.

# %%
rf_pipe = Pipeline([("prep", make_preprocessor()),
                    ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))])
rf_grid = {"model__n_estimators": [200, 400],
           "model__max_depth": [None, 10, 20],
           "model__min_samples_leaf": [1, 5],
           "model__class_weight": [None, "balanced_subsample"]}
rf_search = GridSearchCV(rf_pipe, rf_grid, scoring="f1", cv=cv, n_jobs=-1, return_train_score=True)
rf_search.fit(X_train, y_train)
print("Best RF params:", rf_search.best_params_, "| best CV F1: %.4f" % rf_search.best_score_)
rf_results = pd.DataFrame(rf_search.cv_results_)[
    ["param_model__n_estimators", "param_model__max_depth", "param_model__min_samples_leaf",
     "param_model__class_weight", "mean_train_score", "mean_test_score", "std_test_score"]
].sort_values("mean_test_score", ascending=False).round(4)
rf_results.to_csv("results/rf_grid_results.csv", index=False)
rf_results.head(10)

# %% [markdown]
# ### 6.3 Results on the training (seen) data
# Full cross-validated metrics for each tuned model, plus the score on the whole training set.
# A large gap between training-set and cross-validation scores indicates overfitting.

# %%
best_models = {"Logistic Regression": lr_search.best_estimator_,
               "Random Forest": rf_search.best_estimator_}
rows = []
for name, model in best_models.items():
    cvr = cross_validate(model, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
    row = {"Model": name}
    for m in SCORING:
        row[f"CV {m} (mean)"] = cvr[f"test_{m}"].mean()
        row[f"CV {m} (std)"] = cvr[f"test_{m}"].std()
    train_pred = model.predict(X_train)
    row["Train-set F1"] = f1_score(y_train, train_pred)
    rows.append(row)
train_table = pd.DataFrame(rows).set_index("Model").round(4)
train_table.to_csv("results/training_cv_metrics.csv")
train_table.T

# %% [markdown]
# ## 7. Evaluation on the unseen test set
# The test set has not been used for anything so far. Each tuned model is evaluated once on it.

# %%
def evaluate(name, y_true, y_pred, y_prob):
    return {"Model": name,
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred),
            "F1": f1_score(y_true, y_pred),
            "ROC-AUC": roc_auc_score(y_true, y_prob),
            "PR-AUC": average_precision_score(y_true, y_prob)}

baseline.fit(X_train, y_train)
test_rows = [evaluate("Baseline (majority class)", y_test, baseline.predict(X_test),
                      baseline.predict_proba(X_test)[:, 1])]
probs = {}
for name, model in best_models.items():
    probs[name] = model.predict_proba(X_test)[:, 1]
    test_rows.append(evaluate(name, y_test, model.predict(X_test), probs[name]))
    print(f"\n=== {name} ===\n", classification_report(y_test, model.predict(X_test),
                                                     target_names=["No purchase", "Purchase"], digits=4))
test_table = pd.DataFrame(test_rows).set_index("Model").round(4)
test_table.to_csv("results/test_metrics.csv")
test_table

# %%
# Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, model) in zip(axes, best_models.items()):
    ConfusionMatrixDisplay.from_predictions(y_test, model.predict(X_test), ax=ax, colorbar=False,
                                            display_labels=["No purchase", "Purchase"], cmap="Blues")
    ax.set_title(name)
fig.suptitle("Confusion matrices on the test set")
plt.tight_layout(); plt.savefig("figures/fig6_confusion_matrices.png"); plt.show()
cms = {name: confusion_matrix(y_test, m.predict(X_test)).tolist() for name, m in best_models.items()}
print(cms)

# %%
# ROC and precision-recall curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, p in probs.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, p):.3f})")
    prec, rec, _ = precision_recall_curve(y_test, p)
    axes[1].plot(rec, prec, label=f"{name} (AP = {average_precision_score(y_test, p):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate"); axes[0].set_title("ROC curve")
axes[1].axhline(y_test.mean(), color="k", ls="--", lw=1, label=f"Baseline (prevalence = {y_test.mean():.3f})")
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Precision–recall curve")
for ax in axes: ax.legend(fontsize=8)
fig.suptitle("ROC and precision–recall curves on the test set")
plt.tight_layout(); plt.savefig("figures/fig7_roc_pr_curves.png"); plt.show()

# %%
# Model comparison bar chart
plot_df = test_table.drop(index="Baseline (majority class)")[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]]
ax = plot_df.T.plot(kind="bar", figsize=(10, 4), color=["#8da0cb", "#66c2a5"], rot=0)
ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
ax.set_title("Test-set metrics: Logistic Regression vs Random Forest")
for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=7)
plt.tight_layout(); plt.savefig("figures/fig8_model_comparison.png"); plt.show()

# %% [markdown]
# ### 7.1 Which features drive the predictions?
# * Logistic Regression: the coefficients (on standardised features) show direction and strength of each feature's effect.
# * Random Forest: **permutation importance** on the test set – how much ROC-AUC drops when a feature's values are shuffled.
#   This is more reliable than the built-in impurity importance, which is biased towards features with many unique values.

# %%
lr_model = best_models["Logistic Regression"]
coef = pd.Series(lr_model.named_steps["model"].coef_[0],
                 index=lr_model.named_steps["prep"].get_feature_names_out())
coef.index = [i.split("__", 1)[1] for i in coef.index]
top_coef = coef.reindex(coef.abs().sort_values(ascending=False).index).head(12)
top_coef.round(4).to_csv("results/lr_top_coefficients.csv")

perm = permutation_importance(best_models["Random Forest"], X_test, y_test, scoring="roc_auc",
                              n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
perm_imp = pd.Series(perm.importances_mean, index=features).sort_values(ascending=False)
perm_imp.round(4).to_csv("results/rf_permutation_importance.csv")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
top_coef[::-1].plot(kind="barh", ax=axes[0], color=["#fc8d62" if v > 0 else "#8da0cb" for v in top_coef[::-1]])
axes[0].set_title("Logistic Regression – largest coefficients"); axes[0].set_xlabel("Coefficient (standardised)")
perm_imp.head(10)[::-1].plot(kind="barh", ax=axes[1], color="#66c2a5")
axes[1].set_title("Random Forest – permutation importance"); axes[1].set_xlabel("Mean drop in ROC-AUC")
fig.suptitle("Feature influence")
plt.tight_layout(); plt.savefig("figures/fig9_feature_importance.png"); plt.show()
print(top_coef.round(3)); print(perm_imp.head(10).round(4))

# %% [markdown]
# ## 8. Further modelling improvement: decision-threshold tuning
# Both models label a session as "purchase" when the predicted probability is ≥ 0.5. With an imbalanced target,
# a different threshold can give a better precision/recall trade-off. The threshold is chosen using
# **out-of-fold predictions on the training set** (so the test set is still not used for any decision),
# picking the value that maximises F1. It is then applied once to the test set.

# %%
thr_rows = []
thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
chosen = {}
for name, model in best_models.items():
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    f1s = [f1_score(y_train, (oof >= t).astype(int)) for t in thresholds]
    best_t = float(thresholds[int(np.argmax(f1s))])
    chosen[name] = best_t
    pred_t = (probs[name] >= best_t).astype(int)
    r = evaluate(f"{name} (threshold {best_t:.2f})", y_test, pred_t, probs[name])
    thr_rows.append(r)
    print(f"{name}: best out-of-fold threshold = {best_t:.2f} (OOF F1 = {max(f1s):.4f})")
thr_table = pd.concat([test_table.drop(index="Baseline (majority class)"),
                       pd.DataFrame(thr_rows).set_index("Model").round(4)])
thr_table.to_csv("results/threshold_tuned_test_metrics.csv")
thr_table

# %%
# Save key facts used in the report
facts = {
    "rows_raw": int(n_before), "duplicates_removed": int(n_before - len(df)), "rows_clean": int(len(df)),
    "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
    "lr_best_params": {k: str(v) for k, v in lr_search.best_params_.items()},
    "rf_best_params": {k: str(v) for k, v in rf_search.best_params_.items()},
    "thresholds": chosen, "confusion_matrices": cms,
    "sklearn": sklearn.__version__, "pandas": pd.__version__,
}
with open("results/key_facts.json", "w") as f:
    json.dump(facts, f, indent=2)
facts

# %% [markdown]
# ## 9. Summary
# See the report for full interpretation. All numbers quoted in the report come from the outputs above
# and the CSV files saved in `results/`.
