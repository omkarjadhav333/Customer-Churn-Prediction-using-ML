"""
train.py — Customer Churn Prediction (Kaggle Telecom dataset)
Run: python train.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT       = Path(__file__).parent
DATA_PATH  = ROOT / "data" / "telecom_customer_churn.csv"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(ROOT))
from utils.preprocessor import ChurnPreprocessor


def main():
    print("=" * 45)
    print("  Customer Churn Prediction — Training")
    print("=" * 45 + "\n")

    # ── load ───────────────────────────────────────
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"  Shape       : {df.shape}")
    churned = (df["Customer Status"] == "Churned").sum()
    print(f"  Churned     : {churned} ({churned/len(df):.1%})")
    print(f"  Stayed      : {(df['Customer Status']=='Stayed').sum()}\n")

    # ── preprocess ─────────────────────────────────
    prep = ChurnPreprocessor()
    X, y = prep.fit_transform(df)
    print(f"Features: {X.shape[1]}  |  Samples: {X.shape[0]}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # ── train ──────────────────────────────────────
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost":             XGBClassifier(n_estimators=200, learning_rate=0.05,
                                             eval_metric="logloss", random_state=42),
    }
    for name, m in models.items():
        print(f"Training {name}...")
        m.fit(X_train, y_train)

    # ── evaluate ───────────────────────────────────
    results = {}
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Confusion Matrices", fontsize=14)

    for ax, (name, m) in zip(axes, models.items()):
        y_pred  = m.predict(X_test)
        y_proba = m.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        results[name] = {"accuracy": round(acc, 4), "roc_auc": round(auc, 4)}

        print(f"\n{'─'*40}\n  {name}")
        print(f"  Accuracy : {acc:.2%}  |  ROC-AUC : {auc:.4f}")
        print(classification_report(y_test, y_pred,
                                    target_names=["No Churn", "Churn"]))

        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax,
                    xticklabels=["No Churn","Churn"],
                    yticklabels=["No Churn","Churn"])
        ax.set_title(f"{name}\nAcc={acc:.2%}  AUC={auc:.3f}")
        ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")

    plt.tight_layout()
    plt.savefig(MODELS_DIR / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ROC curves
    plt.figure(figsize=(8, 6))
    for name, m in models.items():
        fpr, tpr, _ = roc_curve(y_test, m.predict_proba(X_test)[:, 1])
        plt.plot(fpr, tpr, linewidth=2,
                 label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
    plt.plot([0,1],[0,1],"k--", linewidth=1)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves"); plt.legend(); plt.tight_layout()
    plt.savefig(MODELS_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Feature importance
    xgb = models["XGBoost"]
    import numpy as np
    imp = pd.Series(xgb.feature_importances_, index=prep.feature_names)
    top = imp.nlargest(15).sort_values()
    plt.figure(figsize=(8, 6))
    top.plot(kind="barh", color="#E8593C", edgecolor="none")
    plt.title("Top 15 Features — XGBoost", fontsize=13)
    plt.xlabel("Importance"); plt.tight_layout()
    plt.savefig(MODELS_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # save best
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    joblib.dump(models[best_name], MODELS_DIR / "best_model.pkl")
    with open(MODELS_DIR / "results.json", "w") as f:
        json.dump({"best_model": best_name, "scores": results}, f, indent=2)

    print(f"\n{'═'*45}")
    print(f"  Best model : {best_name}")
    print(f"  ROC-AUC    : {results[best_name]['roc_auc']}")
    print(f"  Saved      : models/best_model.pkl")
    print(f"{'═'*45}")
    print("\nCharts saved to models/")
    print("Run: streamlit run app.py")

if __name__ == "__main__":
    main()
