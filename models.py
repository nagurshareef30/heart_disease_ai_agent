"""
Core module for the Heart Disease Risk Prediction & Lifestyle Recommendation AI Agent.

Contains:
    - Data loading & preprocessing
    - Model builders/trainers for DNN (Keras), MLP (scikit-learn), TabNet (pytorch-tabnet)
    - Evaluation helpers
    - Rule-based lifestyle recommendation engine
    - HeartHealthAgent: combines all three models (ensemble) + recommendations
"""

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

SEED = 42
FEATURE_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                 "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
TARGET_COL = "target"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df


def preprocess(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler


# --------------------------------------------------------------------------
# Model builders / trainers
# --------------------------------------------------------------------------
def build_and_train_dnn(X_train_scaled, y_train, epochs=100, patience=15, verbose=0):
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks

    tf.random.set_seed(SEED)

    model = models.Sequential([
        layers.Input(shape=(X_train_scaled.shape[1],)),
        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(64, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),

        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss="binary_crossentropy", metrics=["accuracy"])

    early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                          restore_best_weights=True)

    history = model.fit(
        X_train_scaled, y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=32,
        callbacks=[early_stop],
        verbose=verbose,
    )
    return model, history


def build_and_train_mlp(X_train_scaled, y_train):
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        max_iter=500,
        early_stopping=True,
        random_state=SEED,
    )
    mlp.fit(X_train_scaled, y_train)
    return mlp


def build_and_train_tabnet(X_train_scaled, y_train, X_test_scaled, y_test,
                            max_epochs=80, patience=15, verbose=0):
    import torch
    from pytorch_tabnet.tab_model import TabNetClassifier

    torch.manual_seed(SEED)

    X_train_tab = X_train_scaled.astype(np.float32)
    X_test_tab = X_test_scaled.astype(np.float32)
    y_train_tab = y_train.values.astype(np.int64)
    y_test_tab = y_test.values.astype(np.int64)

    tabnet = TabNetClassifier(
        n_d=16, n_a=16, n_steps=4, gamma=1.5,
        n_independent=2, n_shared=2,
        seed=SEED, verbose=verbose,
        device_name="cuda" if torch.cuda.is_available() else "cpu",
    )
    tabnet.fit(
        X_train=X_train_tab, y_train=y_train_tab,
        eval_set=[(X_test_tab, y_test_tab)],
        eval_name=["valid"],
        eval_metric=["auc"],
        max_epochs=max_epochs,
        patience=patience,
        batch_size=64,
        virtual_batch_size=32,
        drop_last=False,
    )
    return tabnet


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_proba),
    }


def get_confusion_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)


def get_roc_curve(y_true, y_proba):
    return roc_curve(y_true, y_proba)


# --------------------------------------------------------------------------
# Lifestyle recommendation engine
# --------------------------------------------------------------------------
def risk_category(prob: float) -> str:
    if prob < 0.33:
        return "Low"
    elif prob < 0.66:
        return "Moderate"
    return "High"


def generate_lifestyle_recommendations(patient: dict, risk_prob: float):
    """
    patient: dict of raw (unscaled) feature values keyed by FEATURE_COLS.
    risk_prob: predicted probability of heart disease (0-1).
    Returns: (category:str, recommendations:list[str])
    """
    recs = []
    category = risk_category(risk_prob)

    if patient.get("trestbps", 0) >= 140:
        recs.append("Your resting blood pressure is elevated (>=140 mmHg). "
                     "Reduce sodium intake, monitor BP regularly, and consult a "
                     "doctor about hypertension management.")
    elif patient.get("trestbps", 0) >= 130:
        recs.append("Blood pressure is borderline high. Adopt a low-sodium, "
                     "DASH-style diet and increase aerobic activity.")

    if patient.get("chol", 0) >= 240:
        recs.append("Cholesterol is high (>=240 mg/dl). Reduce saturated/trans "
                     "fats, increase fiber (oats, legumes, vegetables), and "
                     "discuss statin therapy with a physician.")
    elif patient.get("chol", 0) >= 200:
        recs.append("Cholesterol is borderline high. Favor lean proteins, "
                     "healthy fats (olive oil, nuts, fish), and limit red/processed meat.")

    if patient.get("fbs", 0) == 1:
        recs.append("Fasting blood sugar is elevated (>120 mg/dl). Limit "
                     "refined sugar and carbs, monitor glucose, and screen for diabetes.")

    if patient.get("thalach", 200) < 120:
        recs.append("Your exercise heart rate response is low, suggesting reduced "
                     "cardiovascular fitness. Start light, supervised aerobic "
                     "exercise (e.g. walking) and build up gradually with medical guidance.")

    if patient.get("exang", 0) == 1:
        recs.append("You experience exercise-induced angina. Avoid strenuous "
                     "exertion until cleared by a cardiologist, and consider a "
                     "supervised cardiac rehab / stress-test evaluation.")

    if patient.get("oldpeak", 0) >= 2:
        recs.append("Significant ST depression detected on exercise testing. "
                     "This warrants prompt cardiology follow-up.")

    recs.append("Maintain a heart-healthy diet rich in vegetables, fruits, "
                 "whole grains, and lean protein; limit alcohol and avoid tobacco.")
    recs.append("Aim for at least 150 minutes/week of moderate aerobic activity "
                 "(brisk walking, cycling, swimming), subject to medical clearance.")
    recs.append("Prioritize 7-8 hours of sleep and stress-management practices "
                 "(meditation, breathing exercises, regular routine).")

    if patient.get("age", 0) >= 55:
        recs.append("Given your age group, schedule routine cardiac check-ups "
                     "(annual ECG / lipid panel) even if currently asymptomatic.")

    if category == "High":
        recs.insert(0, "Overall predicted risk is HIGH. Please consult a "
                        "cardiologist promptly for a full clinical evaluation; "
                        "these recommendations do not replace medical advice.")
    elif category == "Moderate":
        recs.insert(0, "Overall predicted risk is MODERATE. Consider a checkup "
                        "with your physician and begin proactive lifestyle changes.")
    else:
        recs.insert(0, "Overall predicted risk is LOW. Keep up preventive habits "
                        "and routine health screenings.")

    return category, recs


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
class HeartHealthAgent:
    def __init__(self, dnn, mlp, tabnet, scaler, feature_cols=FEATURE_COLS):
        self.dnn = dnn
        self.mlp = mlp
        self.tabnet = tabnet
        self.scaler = scaler
        self.feature_cols = feature_cols

    def _preprocess(self, patient: dict):
        row = pd.DataFrame([{c: patient[c] for c in self.feature_cols}])
        return self.scaler.transform(row)

    def predict(self, patient: dict) -> dict:
        X_scaled = self._preprocess(patient)

        p_dnn = float(self.dnn.predict(X_scaled, verbose=0).ravel()[0])
        p_mlp = float(self.mlp.predict_proba(X_scaled)[:, 1][0])
        p_tab = float(self.tabnet.predict_proba(X_scaled.astype(np.float32))[:, 1][0])

        ensemble_prob = float(np.mean([p_dnn, p_mlp, p_tab]))

        return {
            "DNN_probability": round(p_dnn, 4),
            "MLP_probability": round(p_mlp, 4),
            "TabNet_probability": round(p_tab, 4),
            "Ensemble_probability": round(ensemble_prob, 4),
        }

    def full_report(self, patient: dict) -> dict:
        preds = self.predict(patient)
        category, recommendations = generate_lifestyle_recommendations(
            patient, preds["Ensemble_probability"]
        )
        return {
            "predictions": preds,
            "risk_category": category,
            "recommendations": recommendations,
        }


# --------------------------------------------------------------------------
# Persistence helpers
# --------------------------------------------------------------------------
def save_artifacts(save_dir, dnn, mlp, tabnet, scaler):
    os.makedirs(save_dir, exist_ok=True)
    dnn.save(os.path.join(save_dir, "dnn_model.keras"))
    joblib.dump(mlp, os.path.join(save_dir, "mlp_model.joblib"))
    tabnet.save_model(os.path.join(save_dir, "tabnet_model"))
    joblib.dump(scaler, os.path.join(save_dir, "scaler.joblib"))


def artifacts_exist(save_dir) -> bool:
    return (
        os.path.exists(os.path.join(save_dir, "dnn_model.keras"))
        and os.path.exists(os.path.join(save_dir, "mlp_model.joblib"))
        and os.path.exists(os.path.join(save_dir, "tabnet_model.zip"))
        and os.path.exists(os.path.join(save_dir, "scaler.joblib"))
    )


def load_artifacts(save_dir):
    import tensorflow as tf
    from pytorch_tabnet.tab_model import TabNetClassifier

    dnn = tf.keras.models.load_model(os.path.join(save_dir, "dnn_model.keras"))
    mlp = joblib.load(os.path.join(save_dir, "mlp_model.joblib"))
    scaler = joblib.load(os.path.join(save_dir, "scaler.joblib"))

    tabnet = TabNetClassifier()
    tabnet.load_model(os.path.join(save_dir, "tabnet_model.zip"))

    return dnn, mlp, tabnet, scaler
