"""
preprocessor.py — adapted for Kaggle Telecom Customer Churn dataset (38 columns)
"""
from __future__ import annotations

import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler

MODELS_DIR = Path(__file__).parent.parent / "models"

DROP_COLS = [
    "Customer ID", "City", "Zip Code", "Latitude", "Longitude",
    "Churn Category", "Churn Reason", "Offer",
]

BINARY_COLS = [
    "Married", "Phone Service", "Multiple Lines", "Online Security",
    "Online Backup", "Device Protection Plan", "Premium Tech Support",
    "Streaming TV", "Streaming Movies", "Streaming Music",
    "Unlimited Data", "Paperless Billing",
]

MULTI_COLS = [
    "Gender", "Internet Service", "Internet Type", "Contract", "Payment Method",
]

SCALE_COLS = [
    "Age", "Number of Referrals", "Tenure in Months",
    "Avg Monthly Long Distance Charges", "Avg Monthly GB Download",
    "Monthly Charge", "Total Charges", "Total Refunds",
    "Total Extra Data Charges", "Total Long Distance Charges", "Total Revenue",
]

class ChurnPreprocessor:
    def __init__(self):
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()
        self.feature_names: list[str] = []

    def fit_transform(self, df: pd.DataFrame):
        df = df.copy()

        # target: Churned = 1, Stayed/Joined = 0
        df["Churn"] = (df["Customer Status"] == "Churned").astype(int)
        df.drop(columns=["Customer Status"] + DROP_COLS, errors="ignore", inplace=True)

        # Number of Dependents — keep as numeric
        # binary yes/no
        for col in BINARY_COLS:
            if col in df.columns:
                df[col] = df[col].map(lambda x: 1 if str(x).strip() == "Yes" else 0)

        # label encode multi-category
        for col in MULTI_COLS:
            if col in df.columns:
                df[col] = df[col].astype(str).fillna("Unknown")
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self.label_encoders[col] = le

        # scale numeric
        existing = [c for c in SCALE_COLS if c in df.columns]
        df[existing] = df[existing].apply(pd.to_numeric, errors="coerce").fillna(0)
        df[existing] = self.scaler.fit_transform(df[existing])

        # drop any remaining non-numeric
        df = df.select_dtypes(include=[np.number])

        X = df.drop(columns=["Churn"])
        y = df["Churn"]
        self.feature_names = list(X.columns)

        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(self, MODELS_DIR / "preprocessor.pkl")
        return X, y

    def transform_single(self, data: dict) -> pd.DataFrame:
        df = pd.DataFrame([data])

        for col in BINARY_COLS:
            if col in df.columns:
                df[col] = df[col].map(lambda x: 1 if str(x).strip() == "Yes" else 0)

        for col, le in self.label_encoders.items():
            if col in df.columns:
                val = str(df[col].iloc[0])
                df[col] = le.transform([val])[0] if val in le.classes_ else 0

        existing = [c for c in SCALE_COLS if c in df.columns]
        df[existing] = df[existing].apply(pd.to_numeric, errors="coerce").fillna(0)
        df[existing] = self.scaler.transform(df[existing])

        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        return df[self.feature_names]
