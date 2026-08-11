# ❤️ AI Agent for Heart Disease Risk Prediction and Lifestyle Recommendation

An AI agent that predicts heart disease risk using three models — **DNN**, **MLP**,
and **TabNet** — ensembles their outputs, and generates personalized lifestyle
recommendations. Includes a **Streamlit** web UI, a ready-to-run **Google Colab
notebook**, and a plain-Python script version.

## Project Structure

```
heart_disease_ai_agent/
├── app.py                       # Streamlit UI (main entry point)
├── models.py                    # Data pipeline, model training, agent, recommendation engine
├── data/
│   └── heart.csv                # Dataset (13 features + target)
├── saved_models/                # Trained models are cached here after first run
├── Heart_Disease_AI_Agent.ipynb # Google Colab notebook version
├── heart_disease_agent.py       # Plain-script version (Colab-cell-marked)
├── requirements.txt
└── README.md
```

## Dataset

`data/heart.csv` — 1025 rows, 13 clinical features + binary `target`
(1 = heart disease present, 0 = absent):

`age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target`

## Run the Streamlit App Locally

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

**First run note:** the app trains DNN, MLP, and TabNet the first time it starts
(this can take a couple of minutes on CPU). Trained models are then cached to
`saved_models/` and reused on every subsequent run/restart — no retraining needed
unless you delete that folder.

## App Pages

- **🏠 Home** — project overview
- **🔮 Predict Risk** — enter a patient's clinical values and get per-model
  probabilities, an ensembled risk score, a risk category (Low/Moderate/High),
  and personalized lifestyle recommendations
- **📊 Model Performance** — Accuracy / Precision / Recall / F1 / ROC-AUC table,
  bar chart comparison, confusion matrices, and ROC curves for all three models
- **📁 Dataset Overview** — data preview, class balance, summary stats, and a
  correlation heatmap

## Run in Google Colab

Two options are included:

1. **`Heart_Disease_AI_Agent.ipynb`** — upload directly to Colab (File → Upload
   notebook) and Run All. It will prompt you to upload `heart.csv`.
2. **`heart_disease_agent.py`** — paste into a single Colab cell and run, or
   split by the `# %%` markers.

## Disclaimer

This project is for **educational/demonstration purposes only**. It is not a
certified medical device and must not be used for real clinical decision-making.
Always consult a qualified healthcare professional.
