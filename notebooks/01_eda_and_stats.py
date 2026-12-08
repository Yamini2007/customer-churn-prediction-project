"""
01_eda_and_stats.py
Exploratory Data Analysis + Statistical Hypothesis Testing
for Customer Churn Prediction.

Covers:
- Data cleaning
- Distribution analysis
- Correlation analysis
- Chi-square test (categorical vs churn)
- T-test (numerical vs churn)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

DATA_PATH = "../data/Telco-Customer-Churn.csv"
FIG_DIR = "../data/figures"

import os
os.makedirs(FIG_DIR, exist_ok=True)

# ── LOAD ──────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print(df.head())

# ── CLEANING ──────────────────────────────────────────────────────────────
# TotalCharges has some blank strings -> convert to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("\nMissing values after conversion:\n", df.isnull().sum()[df.isnull().sum() > 0])

# Drop rows with missing TotalCharges (only ~11 rows, customers with tenure=0)
df = df.dropna(subset=["TotalCharges"])

# Drop customerID (not predictive)
df = df.drop(columns=["customerID"])

# Encode target
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

print("\nChurn rate: {:.2f}%".format(df["Churn"].mean() * 100))

# ── DISTRIBUTION ANALYSIS ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
    sns.histplot(data=df, x=col, hue="Churn", kde=True, ax=ax, bins=30)
    ax.set_title(f"{col} distribution by Churn")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/distributions.png", dpi=120)
plt.close()
print(f"\nSaved: {FIG_DIR}/distributions.png")

# ── CORRELATION ANALYSIS ──────────────────────────────────────────────────
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()

plt.figure(figsize=(6, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix (Numeric Features)")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/correlation.png", dpi=120)
plt.close()
print(f"Saved: {FIG_DIR}/correlation.png")
print("\nCorrelation with Churn:\n", corr["Churn"].sort_values(ascending=False))

# ── HYPOTHESIS TESTING ────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("HYPOTHESIS TESTS")
print("=" * 60)

# 1) T-TEST: Is mean tenure significantly different for churned vs retained?
tenure_churn = df[df["Churn"] == 1]["tenure"]
tenure_no_churn = df[df["Churn"] == 0]["tenure"]

t_stat, p_val = stats.ttest_ind(tenure_churn, tenure_no_churn, equal_var=False)
print(f"\n[T-Test] Tenure: Churned mean={tenure_churn.mean():.2f}, "
      f"Retained mean={tenure_no_churn.mean():.2f}")
print(f"t-statistic = {t_stat:.4f}, p-value = {p_val:.6f}")
print("=> Statistically significant difference" if p_val < 0.05
      else "=> No significant difference")

# 2) CHI-SQUARE TEST: Is Contract type associated with Churn?
contingency = pd.crosstab(df["Contract"], df["Churn"])
chi2, p_chi, dof, expected = stats.chi2_contingency(contingency)
print(f"\n[Chi-Square] Contract vs Churn")
print(contingency)
print(f"chi2 = {chi2:.4f}, p-value = {p_chi:.6e}, dof = {dof}")
print("=> Significant association" if p_chi < 0.05
      else "=> No significant association")

# 3) CHI-SQUARE TEST: Is InternetService associated with Churn?
contingency2 = pd.crosstab(df["InternetService"], df["Churn"])
chi2_2, p_chi2, dof2, _ = stats.chi2_contingency(contingency2)
print(f"\n[Chi-Square] InternetService vs Churn")
print(contingency2)
print(f"chi2 = {chi2_2:.4f}, p-value = {p_chi2:.6e}, dof = {dof2}")
print("=> Significant association" if p_chi2 < 0.05
      else "=> No significant association")

# Save cleaned data for modeling step
df.to_csv("../data/cleaned_churn.csv", index=False)
print("\nCleaned data saved to ../data/cleaned_churn.csv")
print("\nEDA complete.")
