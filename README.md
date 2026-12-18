# Bank Customer Churn Prediction (ANN)

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://churnmodellingannclassification-grcsmmya2mn6ysg4xvrdwg.streamlit.app/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

An end-to-end Deep Learning web application that predicts whether a bank customer is likely to churn using an Artificial Neural Network (ANN) built with TensorFlow/Keras, scikit-learn, and Streamlit.

**Live Demo:** https://churnmodellingannclassification-grcsmmya2mn6ysg4xvrdwg.streamlit.app/

---

## Features

- **Interactive Single Prediction:** Clean two-column customer profile form with realistic input bounds and validation.
- **Cached Model Loading:** Uses `@st.cache_resource` so model and preprocessing artifacts load once per session.
- **Adjustable Threshold & Risk Bands:** Customizable churn cutoff slider with `Low` (< 30%), `Medium` (30–60%), and `High` (≥ 60%) risk labels.
- **Quick Sample Presets:** One-click Low, Medium, and High risk sample profiles in the sidebar.
- **Batch CSV Scoring:** Download a template CSV, upload customer lists, view summary KPIs sorted by risk, and export scored predictions.
- **Dual Artifact Support:** Automatically loads upgraded `model.keras` + `preprocessor.joblib` when available, with seamless fallback to legacy `model.h5` + separate `.pkl` encoders.

---

## Dataset

- **File:** `data/Churn_Modelling.csv`
- **Size:** 10,000 customer records, 14 original columns
- **Target:** `Exited` (`1` = Churned, `0` = Stayed)
- **Dropped Identifiers:** `RowNumber`, `CustomerId`, `Surname`
- **Input Features (10 raw → 12 encoded):**
  `CreditScore`, `Geography` (`France`, `Germany`, `Spain`), `Gender` (`Female`, `Male`), `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`

---

## Model Architecture & Performance

The upgraded pipeline (`artifacts/model.keras` + `artifacts/preprocessor.joblib`) was trained via `python -m src.train` on TensorFlow 2.20 / Keras 3.16 / scikit-learn 1.7.2:

- `Input(12)` → `Dense(64, relu)` → `Dropout(0.2)` → `Dense(32, relu)` → `Dropout(0.2)` → `Dense(1, sigmoid)`
- Stratified 80/20 split **before** fitting `ColumnTransformer` (zero data leakage)
- Adam (`lr=0.005`), Binary Cross-Entropy, `EarlyStopping(patience=7, restore_best_weights=True)`

| Metric (Holdout Test, 2,000 rows) | Value |
|---|---:|
| **Accuracy** | **86.3%** |
| **ROC-AUC** | **0.8670** |
| **Precision** | **0.7830** |
| **Recall** | **0.4521** |
| **F1-Score** | **0.5732** |

**Confusion Matrix:** `[[1542, 51], [223, 184]]` (17 epochs, saved in [`artifacts/metrics.json`](artifacts/metrics.json))

*(Legacy `artifacts/model.h5` + `.pkl` encoders are kept for backward compatibility with `notebooks/02_prediction.ipynb`; `app.py` automatically prefers the upgraded `model.keras` + `preprocessor.joblib` pipeline.)*

---

## Project Structure

```text
ANN_Classification/
├── app.py                        # Streamlit web application
├── src/
│   ├── __init__.py
│   ├── predict.py                # Validation, preprocessing & inference helpers
│   └── train.py                  # Leak-free reproducible training script
├── artifacts/
│   ├── model.h5                  # Shipped legacy Keras model (2,945 params)
│   ├── label_encoder_gender.pkl  # Fitted Gender LabelEncoder
│   ├── onehot_encoder_geo.pkl    # Fitted Geography OneHotEncoder
│   └── scaler.pkl                # Fitted StandardScaler
├── data/
│   └── Churn_Modelling.csv       # Bank customer churn dataset
├── notebooks/
│   ├── 01_training.ipynb         # Original training & exploration notebook
│   └── 02_prediction.ipynb       # Original single-sample inference notebook
├── requirements.txt              # Runtime dependencies (pinned ranges)
├── requirements-dev.txt          # Training & notebook dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/SHAxSOURAV/Churn_Modelling_ANN_Classification.git
cd Churn_Modelling_ANN_Classification
```

### 2. Create a virtual environment & install dependencies

Python **3.10–3.12** is recommended for TensorFlow wheel compatibility.

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the Streamlit app

```bash
streamlit run app.py
```

---

## Retraining the Upgraded Pipeline (Optional)

To generate `artifacts/model.keras`, `artifacts/preprocessor.joblib`, and `artifacts/metrics.json`:

```bash
pip install -r requirements-dev.txt
python -m src.train --epochs 100
```

Enable TensorBoard logging if needed:

```bash
python -m src.train --tensorboard
tensorboard --logdir logs/fit
```

Once generated, `app.py` automatically detects and loads the upgraded pipeline artifacts.

---

## Security & Notes

- Only load `.pkl` / `.joblib` / `.h5` artifacts from trusted sources.
- Profile observations shown in the UI are simple dataset heuristics, not SHAP attributions.

## License

Licensed under the [GNU General Public License v3.0](LICENSE).
