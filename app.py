"""
Streamlit UI — AI Agent for Heart Disease Risk Prediction and Lifestyle Recommendation
Models: DNN (Keras), MLP (scikit-learn), TabNet (pytorch-tabnet)

Run with:
    streamlit run app.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from models import (
    FEATURE_COLS, load_data, preprocess,
    build_and_train_dnn, build_and_train_mlp, build_and_train_tabnet,
    compute_metrics, get_confusion_matrix, get_roc_curve,
    HeartHealthAgent, generate_lifestyle_recommendations,
    save_artifacts, artifacts_exist, load_artifacts,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "heart.csv")
SAVE_DIR = os.path.join(BASE_DIR, "saved_models")

st.set_page_config(
    page_title="Heart Disease Risk AI Agent",
    page_icon="❤️",
    layout="wide",
)


# --------------------------------------------------------------------------
# Cached pipeline: load data, train (or load) models once per server session
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_pipeline():
    df = load_data(DATA_PATH)
    (X_train, X_test, y_train, y_test,
     X_train_scaled, X_test_scaled, scaler) = preprocess(df)

    if artifacts_exist(SAVE_DIR):
        dnn, mlp, tabnet, scaler = load_artifacts(SAVE_DIR)
    else:
        dnn, _ = build_and_train_dnn(X_train_scaled, y_train, epochs=100, patience=15)
        mlp = build_and_train_mlp(X_train_scaled, y_train)
        tabnet = build_and_train_tabnet(
            X_train_scaled, y_train, X_test_scaled, y_test,
            max_epochs=80, patience=15,
        )
        save_artifacts(SAVE_DIR, dnn, mlp, tabnet, scaler)

    # Evaluate each model on the held-out test set
    dnn_proba = dnn.predict(X_test_scaled, verbose=0).ravel()
    dnn_pred = (dnn_proba >= 0.5).astype(int)

    mlp_proba = mlp.predict_proba(X_test_scaled)[:, 1]
    mlp_pred = mlp.predict(X_test_scaled)

    tabnet_proba = tabnet.predict_proba(X_test_scaled.astype(np.float32))[:, 1]
    tabnet_pred = (tabnet_proba >= 0.5).astype(int)

    metrics = {
        "DNN": compute_metrics(y_test, dnn_pred, dnn_proba),
        "MLP": compute_metrics(y_test, mlp_pred, mlp_proba),
        "TabNet": compute_metrics(y_test, tabnet_pred, tabnet_proba),
    }
    preds_for_plots = {
        "DNN": (dnn_pred, dnn_proba),
        "MLP": (mlp_pred, mlp_proba),
        "TabNet": (tabnet_pred, tabnet_proba),
    }

    agent = HeartHealthAgent(dnn, mlp, tabnet, scaler, FEATURE_COLS)

    return {
        "df": df,
        "agent": agent,
        "metrics": metrics,
        "preds_for_plots": preds_for_plots,
        "y_test": y_test,
        "X_test": X_test,
    }


# --------------------------------------------------------------------------
# UI helpers
# --------------------------------------------------------------------------
LABELS = {
    "sex": {1: "Male", 0: "Female"},
    "cp": {0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Asymptomatic"},
    "fbs": {1: "Yes (>120 mg/dl)", 0: "No"},
    "restecg": {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"},
    "exang": {1: "Yes", 0: "No"},
    "slope": {0: "Upsloping", 1: "Flat", 2: "Downsloping"},
    "thal": {0: "Unknown", 1: "Fixed defect", 2: "Normal", 3: "Reversible defect"},
}


def risk_badge(category: str):
    color = {"Low": "#2ecc71", "Moderate": "#f39c12", "High": "#e74c3c"}[category]
    st.markdown(
        f"""<div style="background-color:{color}; padding:14px; border-radius:10px;
        text-align:center; color:white; font-size:22px; font-weight:700;">
        Risk Category: {category}
        </div>""",
        unsafe_allow_html=True,
    )


def patient_input_form():
    st.subheader("Enter Patient Clinical Data")
    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.slider("Age", 18, 100, 54)
        sex = st.selectbox("Sex", options=[1, 0], format_func=lambda x: LABELS["sex"][x])
        cp = st.selectbox("Chest Pain Type", options=[0, 1, 2, 3],
                           format_func=lambda x: LABELS["cp"][x])
        trestbps = st.slider("Resting Blood Pressure (mmHg)", 80, 220, 130)
        oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)

    with c2:
        chol = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 240)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[1, 0],
                            format_func=lambda x: LABELS["fbs"][x])
        restecg = st.selectbox("Resting ECG", options=[0, 1, 2],
                                format_func=lambda x: LABELS["restecg"][x])
        thalach = st.slider("Max Heart Rate Achieved", 60, 220, 150)
        slope = st.selectbox("Slope of Peak Exercise ST Segment", options=[0, 1, 2],
                              format_func=lambda x: LABELS["slope"][x])

    with c3:
        exang = st.selectbox("Exercise-Induced Angina", options=[1, 0],
                              format_func=lambda x: LABELS["exang"][x])
        ca = st.selectbox("Number of Major Vessels Colored (0-4)", options=[0, 1, 2, 3, 4])
        thal = st.selectbox("Thalassemia", options=[0, 1, 2, 3],
                             format_func=lambda x: LABELS["thal"][x])

    return {
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
    }


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def page_home():
    st.title("❤️ AI Agent for Heart Disease Risk Prediction & Lifestyle Recommendation")
    st.markdown("""
This app trains **three models** — a Deep Neural Network (DNN), a Multi-Layer
Perceptron (MLP), and **TabNet** — on the UCI-style heart disease dataset, ensembles
their predictions, and produces a personalized lifestyle recommendation report.

**Use the sidebar to:**
- 🔮 **Predict Risk** — enter a patient's clinical values and get a risk report
- 📊 **Model Performance** — compare Accuracy / Precision / Recall / F1 / ROC-AUC across models
- 📁 **Dataset Overview** — explore the training data

> ⚠️ **Disclaimer:** Educational demo only — not a certified medical device.
> Always consult a qualified healthcare professional for medical decisions.
""")


def page_predict(pipeline):
    st.title("🔮 Predict Heart Disease Risk")
    patient = patient_input_form()

    if st.button("Run Prediction", type="primary", use_container_width=True):
        with st.spinner("Running DNN, MLP, and TabNet..."):
            report = pipeline["agent"].full_report(patient)

        preds = report["predictions"]
        st.markdown("---")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("DNN", f"{preds['DNN_probability']*100:.1f}%")
        m2.metric("MLP", f"{preds['MLP_probability']*100:.1f}%")
        m3.metric("TabNet", f"{preds['TabNet_probability']*100:.1f}%")
        m4.metric("Ensemble (Final)", f"{preds['Ensemble_probability']*100:.1f}%")

        st.markdown("")
        risk_badge(report["risk_category"])

        st.markdown("### 🩺 Lifestyle Recommendations")
        for i, rec in enumerate(report["recommendations"], 1):
            st.markdown(f"**{i}.** {rec}")


def page_model_performance(pipeline):
    st.title("📊 Model Performance Comparison")

    metrics_df = pd.DataFrame(pipeline["metrics"]).T.round(4)
    st.dataframe(metrics_df, use_container_width=True)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    metrics_df.plot(kind="bar", ax=ax, colormap="viridis")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    plt.xticks(rotation=0)
    st.pyplot(fig)

    st.markdown("### Confusion Matrices")
    cols = st.columns(3)
    y_test = pipeline["y_test"]
    for col, (name, (pred, proba)) in zip(cols, pipeline["preds_for_plots"].items()):
        cm = get_confusion_matrix(y_test, pred)
        fig_cm, ax_cm = plt.subplots(figsize=(3.3, 3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm,
                    xticklabels=["No Disease", "Disease"],
                    yticklabels=["No Disease", "Disease"])
        ax_cm.set_title(name)
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")
        col.pyplot(fig_cm)

    st.markdown("### ROC Curves")
    fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
    for name, (pred, proba) in pipeline["preds_for_plots"].items():
        fpr, tpr, _ = get_roc_curve(y_test, proba)
        auc = pipeline["metrics"][name]["ROC-AUC"]
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curves")
    ax_roc.legend()
    st.pyplot(fig_roc)


def page_dataset_overview(pipeline):
    st.title("📁 Dataset Overview")
    df = pipeline["df"]

    st.write(f"**Shape:** {df.shape[0]} rows x {df.shape[1]} columns")
    st.dataframe(df.head(20), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Target Class Distribution")
        fig, ax = plt.subplots(figsize=(4.5, 4))
        sns.countplot(x="target", data=df, ax=ax, palette="Set2")
        ax.set_xticklabels(["No Disease", "Disease"])
        st.pyplot(fig)

    with c2:
        st.markdown("#### Summary Statistics")
        st.dataframe(df.describe().T, use_container_width=True)

    st.markdown("#### Feature Correlation Heatmap")
    fig2, ax2 = plt.subplots(figsize=(10, 7))
    sns.heatmap(df.corr(), cmap="coolwarm", center=0, annot=False, ax=ax2)
    st.pyplot(fig2)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    st.sidebar.title("❤️ Heart Disease AI Agent")
    page = st.sidebar.radio(
        "Navigate",
        ["🏠 Home", "🔮 Predict Risk", "📊 Model Performance", "📁 Dataset Overview"],
    )

    if page == "🏠 Home":
        page_home()
        return

    with st.spinner("Loading data and preparing models (first run trains all "
                     "three models — this can take a few minutes)..."):
        pipeline = get_pipeline()

    if page == "🔮 Predict Risk":
        page_predict(pipeline)
    elif page == "📊 Model Performance":
        page_model_performance(pipeline)
    elif page == "📁 Dataset Overview":
        page_dataset_overview(pipeline)


if __name__ == "__main__":
    main()
