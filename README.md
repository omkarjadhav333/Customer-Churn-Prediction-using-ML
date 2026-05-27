# Customer Churn Prediction using ML

An end-to-end machine learning project that predicts whether a telecom customer
will churn, with a live Streamlit web app for real-time predictions.

**Dataset:** Kaggle Telecom Customer Churn — 7,043 real customers, 38 features

---

## Project structure

```
churn_prediction/
├── app.py               ← Streamlit web app
├── train.py             ← Model training script
├── requirements.txt
├── data/
│   └── telecom_customer_churn.csv
├── models/              ← Auto-created after training
│   ├── best_model.pkl
│   ├── preprocessor.pkl
│   ├── results.json
│   ├── roc_curves.png
│   ├── confusion_matrices.png
│   └── feature_importance.png
└── utils/
    └── preprocessor.py  ← Data cleaning & encoding
```

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the models
python train.py

# 3. Launch the web app
streamlit run app.py
```

---

## Results

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Logistic Regression | 81.69% | 0.884 |
| Random Forest | 82.90% | 0.888 |
| **XGBoost** ✅ | **84.03%** | **0.898** |

XGBoost was automatically selected as the best model.

---

## Web app features

- **Predict tab** — input customer details, get instant churn prediction with
  probability gauge and personalised retention recommendations
- **Model Performance tab** — ROC curves, confusion matrices, feature importance charts
- **About tab** — project explanation and key churn factors

---

## Key churn factors (from feature importance)

1. **Contract type** — month-to-month customers churn the most
2. **Internet Service** — whether the customer has internet service
3. **Number of Referrals** — customers who refer others are more loyal
4. **Number of Dependents** — families churn less
5. **Streaming TV & Payment Method** — moderate influence

---

## Tech stack

Python · Scikit-learn · XGBoost · Streamlit · Pandas · Matplotlib · Seaborn
