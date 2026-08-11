# %% [markdown]
# # AI Agent for Heart Disease Risk Prediction and Lifestyle Recommendation
# 
# **Models used:** Deep Neural Network (DNN), TabNet, Multi-Layer Perceptron (MLP)
# 
# This notebook:
# 1. Loads and explores the heart disease dataset
# 2. Preprocesses the data
# 3. Trains three models: **DNN** (Keras/TensorFlow), **MLP** (scikit-learn), **TabNet** (pytorch-tabnet)
# 4. Evaluates and compares all three models
# 5. Builds a rule-based **Lifestyle Recommendation Engine**
# 6. Wraps everything into a `HeartHealthAgent` that predicts risk from raw patient inputs and returns personalized lifestyle recommendations
# 
# > **How to run:** Runtime → Run all. When prompted, upload `heart.csv` (the dataset you already have).

# %% [markdown]
# ## 1. Install & Import Libraries

# %%
# Install TabNet (not preinstalled in Colab)
!pip install -q pytorch-tabnet

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve)

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

import torch
from pytorch_tabnet.tab_model import TabNetClassifier

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
torch.manual_seed(SEED)

print("TensorFlow:", tf.__version__)
print("Torch:", torch.__version__)
print("GPU available (torch):", torch.cuda.is_available())

# %% [markdown]
# ## 2. Load Dataset
# 
# Upload `heart.csv` when prompted. If the file is already present in the Colab working directory (e.g. you mounted Drive or already uploaded it), the upload step is skipped automatically.

# %%
import os

DATA_PATH = "heart.csv"

if not os.path.exists(DATA_PATH):
    try:
        from google.colab import files
        print("Please upload heart.csv")
        uploaded = files.upload()
        DATA_PATH = list(uploaded.keys())[0]
    except ImportError:
        raise FileNotFoundError(
            "heart.csv not found and google.colab is unavailable. "
            "Place heart.csv in the working directory and re-run this cell."
        )

df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
df.head()

# %% [markdown]
# ## 3. Exploratory Data Analysis

# %%
print(df.info())
print("\nMissing values per column:\n", df.isnull().sum())
print("\nTarget distribution:\n", df['target'].value_counts())
df.describe().T

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.countplot(x='target', data=df, ax=axes[0], palette='Set2')
axes[0].set_title("Target Class Distribution (0 = No Disease, 1 = Disease)")

corr = df.corr()
sns.heatmap(corr, cmap='coolwarm', center=0, ax=axes[1])
axes[1].set_title("Feature Correlation Heatmap")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Preprocessing
# 
# Expected columns (standard UCI Heart Disease dataset schema):
# 
# `age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target`
# 
# The target column is `target` (0 = no disease, 1 = disease). Adjust `TARGET_COL` below if your CSV uses a different name.

# %%
TARGET_COL = "target"
assert TARGET_COL in df.columns, f"Column '{TARGET_COL}' not found in dataset. Columns: {list(df.columns)}"

FEATURE_COLS = [c for c in df.columns if c != TARGET_COL]

X = df[FEATURE_COLS].copy()
y = df[TARGET_COL].astype(int).copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Train shape:", X_train_scaled.shape, " Test shape:", X_test_scaled.shape)

# %% [markdown]
# ## 5. Shared Evaluation Utility

# %%
results = {}

def evaluate_model(name, y_true, y_pred, y_proba):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_proba)

    results[name] = {"Accuracy": acc, "Precision": prec, "Recall": rec,
                      "F1-Score": f1, "ROC-AUC": auc}

    print(f"--- {name} ---")
    print(classification_report(y_true, y_pred, zero_division=0))
    print(f"ROC-AUC: {auc:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'])
    plt.title(f"{name} - Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.show()

# %% [markdown]
# ## 6. Model 1 — Deep Neural Network (DNN)
# 
# A deeper feed-forward network with BatchNorm + Dropout, trained with early stopping.

# %%
def build_dnn(input_dim):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),

        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

dnn_model = build_dnn(X_train_scaled.shape[1])
dnn_model.summary()

early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=15,
                                      restore_best_weights=True)

history = dnn_model.fit(
    X_train_scaled, y_train,
    validation_split=0.2,
    epochs=150,
    batch_size=32,
    callbacks=[early_stop],
    verbose=0
)

print(f"Training stopped at epoch {len(history.history['loss'])}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['loss'], label='Train Loss')
axes[0].plot(history.history['val_loss'], label='Val Loss')
axes[0].set_title("DNN Loss")
axes[0].legend()

axes[1].plot(history.history['accuracy'], label='Train Acc')
axes[1].plot(history.history['val_accuracy'], label='Val Acc')
axes[1].set_title("DNN Accuracy")
axes[1].legend()
plt.tight_layout()
plt.show()

dnn_proba = dnn_model.predict(X_test_scaled, verbose=0).ravel()
dnn_pred = (dnn_proba >= 0.5).astype(int)
evaluate_model("DNN", y_test, dnn_pred, dnn_proba)

# %% [markdown]
# ## 7. Model 2 — Multi-Layer Perceptron (MLP)
# 
# A shallower scikit-learn MLP classifier for comparison.

# %%
mlp_model = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation='relu',
    solver='adam',
    alpha=1e-4,
    max_iter=500,
    early_stopping=True,
    random_state=SEED
)

mlp_model.fit(X_train_scaled, y_train)

mlp_pred = mlp_model.predict(X_test_scaled)
mlp_proba = mlp_model.predict_proba(X_test_scaled)[:, 1]

evaluate_model("MLP", y_test, mlp_pred, mlp_proba)

# %% [markdown]
# ## 8. Model 3 — TabNet
# 
# TabNet is an attention-based deep learning architecture built specifically for tabular data. It uses raw numpy arrays.

# %%
X_train_tab = X_train_scaled.astype(np.float32)
X_test_tab = X_test_scaled.astype(np.float32)
y_train_tab = y_train.values.astype(np.int64)
y_test_tab = y_test.values.astype(np.int64)

tabnet_model = TabNetClassifier(
    n_d=16, n_a=16, n_steps=4,
    gamma=1.5,
    n_independent=2, n_shared=2,
    seed=SEED,
    verbose=0,
    device_name='cuda' if torch.cuda.is_available() else 'cpu'
)

tabnet_model.fit(
    X_train=X_train_tab, y_train=y_train_tab,
    eval_set=[(X_test_tab, y_test_tab)],
    eval_name=['valid'],
    eval_metric=['auc'],
    max_epochs=150,
    patience=20,
    batch_size=64,
    virtual_batch_size=32,
    drop_last=False
)

# %%
tabnet_proba = tabnet_model.predict_proba(X_test_tab)[:, 1]
tabnet_pred = (tabnet_proba >= 0.5).astype(int)

evaluate_model("TabNet", y_test, tabnet_pred, tabnet_proba)

# %% [markdown]
# ## 9. Model Comparison

# %%
results_df = pd.DataFrame(results).T
results_df = results_df.round(4)
print(results_df)

results_df.plot(kind='bar', figsize=(11, 5), colormap='viridis')
plt.title("Model Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.ylim(0, 1.05)
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()

best_model_name = results_df['ROC-AUC'].idxmax()
print(f"\nBest model by ROC-AUC: {best_model_name}")

# %% [markdown]
# ## 10. Rule-Based Lifestyle Recommendation Engine
# 
# Generates personalized lifestyle guidance from a patient's raw clinical inputs and the model's predicted risk level. This is **educational guidance only**, not a medical diagnosis or treatment plan — patients should consult a qualified doctor.

# %%
def risk_category(prob):
    if prob < 0.33:
        return "Low"
    elif prob < 0.66:
        return "Moderate"
    else:
        return "High"


def generate_lifestyle_recommendations(patient: dict, risk_prob: float):
    """
    patient: dict with raw (unscaled) feature values, using the original
             column names: age, sex, cp, trestbps, chol, fbs, restecg,
             thalach, exang, oldpeak, slope, ca, thal
    risk_prob: predicted probability of heart disease (0-1)
    """
    recs = []
    category = risk_category(risk_prob)

    # Blood pressure
    if patient.get('trestbps', 0) >= 140:
        recs.append("Your resting blood pressure is elevated (>=140 mmHg). "
                     "Reduce sodium intake, monitor BP regularly, and consult a "
                     "doctor about hypertension management.")
    elif patient.get('trestbps', 0) >= 130:
        recs.append("Blood pressure is borderline high. Adopt a low-sodium, "
                     "DASH-style diet and increase aerobic activity.")

    # Cholesterol
    if patient.get('chol', 0) >= 240:
        recs.append("Cholesterol is high (>=240 mg/dl). Reduce saturated/trans "
                     "fats, increase fiber (oats, legumes, vegetables), and "
                     "discuss statin therapy with a physician.")
    elif patient.get('chol', 0) >= 200:
        recs.append("Cholesterol is borderline high. Favor lean proteins, "
                     "healthy fats (olive oil, nuts, fish), and limit red/processed meat.")

    # Fasting blood sugar
    if patient.get('fbs', 0) == 1:
        recs.append("Fasting blood sugar is elevated (>120 mg/dl). Limit "
                     "refined sugar and carbs, monitor glucose, and screen for diabetes.")

    # Max heart rate / exercise tolerance
    if patient.get('thalach', 200) < 120:
        recs.append("Your exercise heart rate response is low, suggesting reduced "
                     "cardiovascular fitness. Start light, supervised aerobic "
                     "exercise (e.g. walking) and build up gradually with medical guidance.")

    # Exercise-induced angina
    if patient.get('exang', 0) == 1:
        recs.append("You experience exercise-induced angina. Avoid strenuous "
                     "exertion until cleared by a cardiologist, and consider a "
                     "supervised cardiac rehab / stress-test evaluation.")

    # ST depression (oldpeak)
    if patient.get('oldpeak', 0) >= 2:
        recs.append("Significant ST depression detected on exercise testing. "
                     "This warrants prompt cardiology follow-up.")

    # Smoking / general lifestyle (not directly in dataset, general advice)
    recs.append("Maintain a heart-healthy diet rich in vegetables, fruits, "
                 "whole grains, and lean protein; limit alcohol and avoid tobacco.")
    recs.append("Aim for at least 150 minutes/week of moderate aerobic activity "
                 "(brisk walking, cycling, swimming), subject to medical clearance.")
    recs.append("Prioritize 7-8 hours of sleep and stress-management practices "
                 "(meditation, breathing exercises, regular routine).")

    # Age-based note
    if patient.get('age', 0) >= 55:
        recs.append("Given your age group, schedule routine cardiac check-ups "
                     "(annual ECG / lipid panel) even if currently asymptomatic.")

    # Risk-based summary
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

# %% [markdown]
# ## 11. `HeartHealthAgent` — Prediction + Recommendation Agent
# 
# Combines all three trained models (ensembled by averaging predicted probabilities) with the recommendation engine into a single agent that takes a raw patient record and returns a full report.

# %%
class HeartHealthAgent:
    def __init__(self, dnn, mlp, tabnet, scaler, feature_cols):
        self.dnn = dnn
        self.mlp = mlp
        self.tabnet = tabnet
        self.scaler = scaler
        self.feature_cols = feature_cols

    def _preprocess(self, patient: dict):
        row = pd.DataFrame([{c: patient[c] for c in self.feature_cols}])
        return self.scaler.transform(row)

    def predict(self, patient: dict):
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

    def full_report(self, patient: dict):
        preds = self.predict(patient)
        category, recommendations = generate_lifestyle_recommendations(
            patient, preds["Ensemble_probability"]
        )

        print("=" * 60)
        print("HEART DISEASE RISK REPORT")
        print("=" * 60)
        for k, v in preds.items():
            print(f"{k:22s}: {v}")
        print(f"{'Risk Category':22s}: {category}")
        print("-" * 60)
        print("Lifestyle Recommendations:")
        for i, r in enumerate(recommendations, 1):
            print(f"  {i}. {r}")
        print("=" * 60)

        return {"predictions": preds, "risk_category": category,
                "recommendations": recommendations}


agent = HeartHealthAgent(dnn_model, mlp_model, tabnet_model, scaler, FEATURE_COLS)
print("Agent ready.")

# %% [markdown]
# ## 12. Demo — Run the Agent on a Sample Patient
# 
# Edit the dictionary below with any patient's raw values, or pull a row from the test set.

# %%
sample_patient = {
    "age": 61, "sex": 1, "cp": 0, "trestbps": 148, "chol": 245,
    "fbs": 0, "restecg": 1, "thalach": 130, "exang": 1,
    "oldpeak": 2.8, "slope": 1, "ca": 2, "thal": 3
}

_ = agent.full_report(sample_patient)

# %%
# Try it on a real row from the test set
sample_idx = X_test.index[0]
real_patient = X_test.loc[sample_idx].to_dict()
actual_label = y_test.loc[sample_idx]

print(f"Actual label for this patient: {'Disease' if actual_label == 1 else 'No Disease'}\n")
_ = agent.full_report(real_patient)

# %% [markdown]
# ## 13. Save Trained Models (optional)

# %%
import joblib

dnn_model.save("dnn_model.keras")
joblib.dump(mlp_model, "mlp_model.joblib")
tabnet_model.save_model("tabnet_model")
joblib.dump(scaler, "scaler.joblib")

print("Saved: dnn_model.keras, mlp_model.joblib, tabnet_model.zip, scaler.joblib")

# %% [markdown]
# ## Notes
# 
# - **Disclaimer:** This tool is for educational/demo purposes only. It is not a certified medical device and must not be used for real clinical decision-making. Always consult a qualified healthcare professional.
# - If your CSV has different column names, update `TARGET_COL` / the schema note in Section 4 accordingly.
# - To improve performance further: try hyperparameter tuning (Optuna/GridSearchCV), k-fold cross-validation, SHAP-based explainability (TabNet has built-in feature importances via `tabnet_model.feature_importances_`), and class-imbalance handling if your dataset isn't balanced.
