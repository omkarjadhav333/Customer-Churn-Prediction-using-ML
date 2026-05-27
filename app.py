"""
app.py — Streamlit web app for Customer Churn Prediction
Run: streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT       = Path(__file__).parent
MODELS_DIR = ROOT / "models"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="wide")

@st.cache_resource
def load_artifacts():
    model  = joblib.load(MODELS_DIR / "best_model.pkl")
    prep   = joblib.load(MODELS_DIR / "preprocessor.pkl")
    with open(MODELS_DIR / "results.json") as f:
        results = json.load(f)
    return model, prep, results

try:
    model, prep, results = load_artifacts()
except Exception as e:
    st.error(f"Model not found. Please run `python train.py` first.\n\n{e}")
    st.stop()

st.title("📊 Customer Churn Prediction")
st.markdown(
    f"**Model:** {results['best_model']}  |  "
    f"**ROC-AUC:** {results['scores'][results['best_model']]['roc_auc']}  |  "
    f"**Accuracy:** {results['scores'][results['best_model']]['accuracy']:.0%}"
)
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["🔍 Predict", "📈 Model Performance", "ℹ️ About"])

# ═══════════════════════════════════════
# TAB 1 — PREDICT
# ═══════════════════════════════════════
with tab1:
    st.subheader("Enter Customer Details")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Demographics**")
        gender      = st.selectbox("Gender", ["Male", "Female"])
        age         = st.slider("Age", 18, 80, 35)
        married     = st.selectbox("Married", ["Yes", "No"])
        dependents  = st.number_input("Number of Dependents", 0, 10, 0)
        referrals   = st.number_input("Number of Referrals", 0, 20, 0)

    with col2:
        st.markdown("**Services**")
        phone       = st.selectbox("Phone Service", ["Yes", "No"])
        multi_lines = st.selectbox("Multiple Lines", ["Yes", "No"])
        internet    = st.selectbox("Internet Service", ["Yes", "No"])
        inet_type   = st.selectbox("Internet Type", ["Fiber Optic", "Cable", "DSL", "None"])
        online_sec  = st.selectbox("Online Security", ["Yes", "No"])
        online_bk   = st.selectbox("Online Backup", ["Yes", "No"])
        device_prot = st.selectbox("Device Protection Plan", ["Yes", "No"])
        tech_sup    = st.selectbox("Premium Tech Support", ["Yes", "No"])
        stream_tv   = st.selectbox("Streaming TV", ["Yes", "No"])
        stream_mov  = st.selectbox("Streaming Movies", ["Yes", "No"])
        stream_mus  = st.selectbox("Streaming Music", ["Yes", "No"])
        unlimited   = st.selectbox("Unlimited Data", ["Yes", "No"])

    with col3:
        st.markdown("**Account**")
        tenure      = st.slider("Tenure (months)", 1, 72, 12)
        contract    = st.selectbox("Contract", ["Month-to-Month", "One Year", "Two Year"])
        paperless   = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment     = st.selectbox("Payment Method", [
            "Credit Card", "Bank Withdrawal", "Mailed Check"])
        monthly     = st.slider("Monthly Charge ($)", 20, 120, 65)
        ld_charges  = st.number_input("Avg Monthly Long Distance Charges ($)", 0.0, 50.0, 10.0)
        gb_download = st.number_input("Avg Monthly GB Download", 0, 100, 15)
        total_chg   = st.number_input("Total Charges ($)", 0.0, 10000.0, float(monthly * tenure))
        total_refund= st.number_input("Total Refunds ($)", 0.0, 500.0, 0.0)
        total_extra = st.number_input("Total Extra Data Charges ($)", 0.0, 200.0, 0.0)
        total_ld    = st.number_input("Total Long Distance Charges ($)", 0.0, 3000.0, float(ld_charges * tenure))
        total_rev   = st.number_input("Total Revenue ($)", 0.0, 12000.0, float(total_chg))

    st.markdown("---")
    predict_btn = st.button("🔮 Predict Churn", type="primary", use_container_width=True)

    if predict_btn:
        customer = {
            "Gender": gender,
            "Age": age,
            "Married": married,
            "Number of Dependents": dependents,
            "Number of Referrals": referrals,
            "Tenure in Months": tenure,
            "Phone Service": phone,
            "Multiple Lines": multi_lines,
            "Internet Service": internet,
            "Internet Type": inet_type,
            "Avg Monthly Long Distance Charges": ld_charges,
            "Avg Monthly GB Download": gb_download,
            "Online Security": online_sec,
            "Online Backup": online_bk,
            "Device Protection Plan": device_prot,
            "Premium Tech Support": tech_sup,
            "Streaming TV": stream_tv,
            "Streaming Movies": stream_mov,
            "Streaming Music": stream_mus,
            "Unlimited Data": unlimited,
            "Contract": contract,
            "Paperless Billing": paperless,
            "Payment Method": payment,
            "Monthly Charge": monthly,
            "Total Charges": total_chg,
            "Total Refunds": total_refund,
            "Total Extra Data Charges": total_extra,
            "Total Long Distance Charges": total_ld,
            "Total Revenue": total_rev,
        }

        X     = prep.transform_single(customer)
        proba = model.predict_proba(X)[0][1]
        pred  = "WILL CHURN" if proba >= 0.5 else "WILL STAY"

        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        c1.metric("Prediction", f"{'🔴' if pred=='WILL CHURN' else '🟢'} {pred}")
        c2.metric("Churn Probability", f"{proba:.1%}")
        risk = "High Risk" if proba > 0.7 else "Medium Risk" if proba > 0.4 else "Low Risk"
        c3.metric("Risk Level", risk)

        fig, ax = plt.subplots(figsize=(6, 1.2))
        ax.barh(0, proba, color="#E84040" if proba >= 0.5 else "#40C040",
                height=0.5, edgecolor="none")
        ax.barh(0, 1-proba, left=proba, color="#EEEEEE", height=0.5, edgecolor="none")
        ax.axvline(0.5, color="gray", linewidth=1, linestyle="--")
        ax.set_xlim(0,1); ax.set_yticks([])
        ax.set_xticks([0,.25,.5,.75,1])
        ax.set_xticklabels(["0%","25%","50%","75%","100%"])
        ax.set_title(f"Churn Probability: {proba:.1%}", fontsize=11)
        ax.spines[["top","right","left"]].set_visible(False)
        st.pyplot(fig); plt.close()

        st.markdown("### 💡 Retention Recommendations")
        tips = []
        if contract == "Month-to-Month":
            tips.append("📋 Offer a discounted **annual contract** to improve retention.")
        if inet_type == "Fiber Optic" and online_sec == "No":
            tips.append("🔒 Bundle **Online Security** — fiber customers without it churn more.")
        if tenure < 12:
            tips.append("🎁 New customer — offer a **loyalty reward at month 3 and 6**.")
        if monthly > 80:
            tips.append("💰 High charges — offer a **bundle discount or loyalty deal**.")
        if payment == "Mailed Check":
            tips.append("💳 Encourage **auto-pay** — it reduces churn significantly.")
        if referrals == 0:
            tips.append("👥 Enroll in **referral program** — referring customers churn less.")
        if not tips:
            tips.append("✅ Healthy profile. Maintain regular engagement.")
        for tip in tips:
            st.markdown(f"- {tip}")

# ═══════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ═══════════════════════════════════════
with tab2:
    st.subheader("Model Comparison")
    scores = results["scores"]
    df_s = pd.DataFrame(scores).T.reset_index()
    df_s.columns = ["Model", "Accuracy", "ROC-AUC"]
    df_s["Accuracy"] = df_s["Accuracy"].map("{:.2%}".format)
    st.dataframe(df_s, use_container_width=True, hide_index=True)
    st.markdown(f"✅ **Best model selected:** {results['best_model']}")
    st.markdown("---")

    c1, c2 = st.columns(2)
    with c1:
        p = MODELS_DIR / "roc_curves.png"
        if p.exists(): st.image(str(p), caption="ROC Curves", use_column_width=True)
    with c2:
        p = MODELS_DIR / "feature_importance.png"
        if p.exists(): st.image(str(p), caption="Feature Importance", use_column_width=True)
    p = MODELS_DIR / "confusion_matrices.png"
    if p.exists(): st.image(str(p), caption="Confusion Matrices", use_column_width=True)

# ═══════════════════════════════════════
# TAB 3 — ABOUT
# ═══════════════════════════════════════
with tab3:
    st.subheader("About This Project")
    st.markdown("""
    ### Customer Churn Prediction System

    Predicts whether a telecom customer will cancel their subscription
    based on their demographics, services, and account details.

    **Dataset:** Kaggle Telecom Customer Churn — 7,043 customers, 38 features

    **Models trained:**
    - Logistic Regression — baseline linear model
    - Random Forest — ensemble of decision trees
    - XGBoost — gradient boosting, typically highest accuracy

    **Key churn factors:**
    - Contract type (month-to-month = highest risk)
    - Tenure (newer customers churn more)
    - Internet type (fiber optic has higher churn)
    - Monthly charges (higher bills = higher risk)
    - Number of referrals (0 referrals = higher risk)

    **Tech stack:** Python · Scikit-learn · XGBoost · Streamlit · Pandas · Matplotlib
    """)
