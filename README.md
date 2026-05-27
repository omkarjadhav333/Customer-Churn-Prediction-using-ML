# Customer Churn Prediction

An end-to-end machine learning project that predicts whether a telecom customer
will churn, with a live Streamlit web app for real-time predictions.

---

## Project structure

```
churn_prediction/
├── app.py               ← Streamlit web app
├── train.py             ← Model training script
├── requirements.txt
├── data/
│   └── telco_churn.csv  ← Dataset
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

## Models trained

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Logistic Regression | ~68% | ~0.74 |
| Random Forest | ~67% | ~0.74 |
| XGBoost | ~66% | ~0.72 |

Best model is automatically selected and saved.

---

## Web app features

- **Predict tab** — input customer details, get instant churn prediction with probability gauge and personalised retention recommendations
- **Model Performance tab** — ROC curves, confusion matrices, feature importance charts
- **About tab** — project explanation and key churn factors

---

## Key churn factors

- Contract type — month-to-month customers churn most
- Tenure — newer customers are higher risk
- Internet service — fiber optic has higher churn rate
- Monthly charges — higher bills correlate with churn
- Payment method — electronic check customers churn more

---

## Tech stack

Python · Scikit-learn · XGBoost · Streamlit · Pandas · Matplotlib · Seaborn
