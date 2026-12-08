"""
02_model_training.py
Train and compare multiple ML models for Customer Churn Prediction.

Models: Logistic Regression, Decision Tree, Random Forest, XGBoost
Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
Includes: Feature importance analysis
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve)
from xgboost import XGBClassifier

FIG_DIR = "../data/figures"
MODEL_DIR = "../models"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ── LOAD CLEANED DATA ──────────────────────────────────────────────────────
df = pd.read_csv("../data/cleaned_churn.csv")

# ── ENCODE CATEGORICAL FEATURES ────────────────────────────────────────────
target = "Churn"
categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df.drop(columns=[target])
y = df[target]

feature_names = X.columns.tolist()

# ── TRAIN/TEST SPLIT ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")

# ── SCALING (for Logistic Regression) ───────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ── MODELS ────────────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                              eval_metric="logloss", random_state=42)
}

results = []
roc_data = {}

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    results.append({
        "Model": name, "Accuracy": acc, "Precision": prec,
        "Recall": rec, "F1": f1, "ROC-AUC": auc
    })

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_data[name] = (fpr, tpr, auc)

    print(f"\n{'='*50}\n{name}\n{'='*50}")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

    # Save confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
    plt.title(f"Confusion Matrix - {name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    fname = name.replace(" ", "_").lower()
    plt.savefig(f"{FIG_DIR}/cm_{fname}.png", dpi=120)
    plt.close()

    # Save model
    joblib.dump(model, f"{MODEL_DIR}/{fname}.pkl")

# ── RESULTS TABLE ────────────────────────────────────────────────────────────
results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(results_df.to_string(index=False))
results_df.to_csv("../data/model_comparison.csv", index=False)

# ── ROC CURVE PLOT ────────────────────────────────────────────────────────────
plt.figure(figsize=(6, 5))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Model Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/roc_curves.png", dpi=120)
plt.close()
print(f"\nSaved: {FIG_DIR}/roc_curves.png")

# ── FEATURE IMPORTANCE (Random Forest & XGBoost) ─────────────────────────────
for name in ["Random Forest", "XGBoost"]:
    model = models[name]
    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=False).head(10)

    plt.figure(figsize=(7, 5))
    sns.barplot(x=importances.values, y=importances.index, palette="viridis")
    plt.title(f"Top 10 Feature Importances - {name}")
    plt.xlabel("Importance")
    plt.tight_layout()
    fname = name.replace(" ", "_").lower()
    plt.savefig(f"{FIG_DIR}/feat_importance_{fname}.png", dpi=120)
    plt.close()
    print(f"\nTop features ({name}):\n{importances}")

# ── SAVE SCALER + ENCODERS + FEATURE NAMES FOR APP ──────────────────────────
joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
joblib.dump(encoders, f"{MODEL_DIR}/encoders.pkl")
joblib.dump(feature_names, f"{MODEL_DIR}/feature_names.pkl")

print("\nAll models and artifacts saved to ../models/")
print("Training complete.")
