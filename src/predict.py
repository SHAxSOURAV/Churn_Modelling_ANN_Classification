"""Preprocessing and inference helpers for customer churn prediction.

Supports both:
- Upgraded pipeline artifacts: ``artifacts/model.keras`` + ``artifacts/preprocessor.joblib``
- Legacy artifacts: ``artifacts/model.h5`` + separate encoder/scaler ``.pkl`` files
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

INPUT_COLUMNS = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

NUMERIC_COLUMNS = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

LEGACY_FEATURE_ORDER = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Geography_France",
    "Geography_Germany",
    "Geography_Spain",
]


def get_risk_level(probability: float) -> str:
    """Map a churn probability in [0, 1] to a human-readable risk band."""
    if probability >= 0.60:
        return "High"
    if probability >= 0.30:
        return "Medium"
    return "Low"


def get_missing_columns(columns: list[str] | Any) -> list[str]:
    """Return required input columns that are missing from a column collection."""
    col_set = set(columns)
    return [col for col in INPUT_COLUMNS if col not in col_set]


def build_churn_insights(record: dict[str, Any]) -> list[str]:
    """Return simple rule-of-thumb observations for a customer profile.

    These are domain-heuristic notes based on common patterns in the
    Churn Modelling dataset — not model-level SHAP attributions.
    """
    notes: list[str] = []

    if int(record.get("IsActiveMember", 1)) == 0:
        notes.append("Customer is inactive — re-engagement outreach may reduce churn risk.")

    age = float(record.get("Age", 0))
    if age >= 45:
        notes.append("Older customers (45+) historically show higher churn rates in this dataset.")

    num_products = int(record.get("NumOfProducts", 1))
    if num_products >= 3:
        notes.append("Holding 3–4 products is strongly correlated with churn in this dataset.")
    elif num_products == 2:
        notes.append("Customers with 2 products tend to be the most stable segment.")

    geography = str(record.get("Geography", ""))
    if geography == "Germany":
        notes.append("Customers from Germany have a higher baseline churn rate than France/Spain.")

    balance = float(record.get("Balance", 0))
    if balance > 100000:
        notes.append("High account balance — worth prioritizing retention if risk is elevated.")

    if not notes:
        notes.append("No major heuristic risk flags detected in this customer profile.")

    return notes


def load_bundle(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Load the best available model + preprocessing artifacts.

    Prefers ``model.keras`` + ``preprocessor.joblib`` produced by ``src/train.py``.
    Falls back to the legacy ``model.h5`` + separate ``.pkl`` files if present.
    Uses ``compile=False`` so legacy HDF5 models load cleanly across Keras 2 and 3.
    """
    import tensorflow as tf

    artifacts_dir = Path(artifacts_dir)
    metrics_path = artifacts_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None

    keras_path = artifacts_dir / "model.keras"
    preprocessor_path = artifacts_dir / "preprocessor.joblib"
    if keras_path.exists() and preprocessor_path.exists():
        import joblib

        return {
            "mode": "pipeline",
            "model": tf.keras.models.load_model(keras_path, compile=False),
            "preprocessor": joblib.load(preprocessor_path),
            "geographies": ["France", "Germany", "Spain"],
            "genders": ["Female", "Male"],
            "metrics": metrics,
        }

    h5_path = artifacts_dir / "model.h5"
    gender_path = artifacts_dir / "label_encoder_gender.pkl"
    geo_path = artifacts_dir / "onehot_encoder_geo.pkl"
    scaler_path = artifacts_dir / "scaler.pkl"

    missing = [p.name for p in (h5_path, gender_path, geo_path, scaler_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifacts in {artifacts_dir}: {', '.join(missing)}. "
            "Run `python -m src.train` to generate them."
        )

    with gender_path.open("rb") as f:
        label_encoder_gender = pickle.load(f)
    with geo_path.open("rb") as f:
        onehot_encoder_geo = pickle.load(f)
    with scaler_path.open("rb") as f:
        scaler = pickle.load(f)

    # Extract fitted categories dynamically from the legacy encoders.
    geographies = [str(x) for x in onehot_encoder_geo.categories_[0].tolist()]
    genders = [str(x) for x in label_encoder_gender.classes_.tolist()]

    return {
        "mode": "legacy",
        "model": tf.keras.models.load_model(h5_path, compile=False),
        "label_encoder_gender": label_encoder_gender,
        "onehot_encoder_geo": onehot_encoder_geo,
        "scaler": scaler,
        "geographies": geographies,
        "genders": genders,
        "metrics": metrics,
    }


def _validate_and_prepare(df: Any, bundle: dict[str, Any]) -> Any:
    """Validate columns, coerce numeric types, and check categorical values."""
    import pandas as pd

    missing = get_missing_columns(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    prepared = df[INPUT_COLUMNS].copy()

    for col in NUMERIC_COLUMNS:
        prepared[col] = pd.to_numeric(prepared[col], errors="coerce")
        if prepared[col].isna().any():
            bad_rows = prepared.index[prepared[col].isna()].tolist()[:5]
            raise ValueError(f"Column '{col}' contains non-numeric or missing values (rows: {bad_rows}).")

    prepared["Geography"] = prepared["Geography"].astype(str).str.strip()
    prepared["Gender"] = prepared["Gender"].astype(str).str.strip()

    valid_geos = set(bundle["geographies"])
    unknown_geos = sorted(set(prepared["Geography"]) - valid_geos)
    if unknown_geos and bundle["mode"] == "legacy":
        raise ValueError(
            f"Unknown Geography value(s): {', '.join(unknown_geos)}. "
            f"Expected one of: {', '.join(sorted(valid_geos))}."
        )

    valid_genders = set(bundle["genders"])
    unknown_genders = sorted(set(prepared["Gender"]) - valid_genders)
    if unknown_genders:
        raise ValueError(
            f"Unknown Gender value(s): {', '.join(unknown_genders)}. "
            f"Expected one of: {', '.join(sorted(valid_genders))}."
        )

    return prepared


def preprocess_dataframe(df: Any, bundle: dict[str, Any]) -> Any:
    """Transform raw customer records into model-ready numpy features."""
    import pandas as pd

    prepared = _validate_and_prepare(df, bundle)

    if bundle["mode"] == "pipeline":
        return bundle["preprocessor"].transform(prepared)

    # Legacy path: pass DataFrame with column name to avoid sklearn UserWarning.
    geo_encoder = bundle["onehot_encoder_geo"]
    gender_encoder = bundle["label_encoder_gender"]
    scaler = bundle["scaler"]

    geo_encoded = geo_encoder.transform(prepared[["Geography"]])
    if hasattr(geo_encoded, "toarray"):
        geo_encoded = geo_encoded.toarray()

    geo_cols = list(geo_encoder.get_feature_names_out(["Geography"]))
    geo_df = pd.DataFrame(geo_encoded, columns=geo_cols, index=prepared.index)

    features = prepared.drop(columns=["Geography"]).copy()
    features["Gender"] = gender_encoder.transform(features["Gender"])
    features = pd.concat([features, geo_df], axis=1)

    feature_order = (
        list(scaler.feature_names_in_)
        if hasattr(scaler, "feature_names_in_")
        else LEGACY_FEATURE_ORDER
    )
    features = features[feature_order]
    return scaler.transform(features)


def predict_batch(df: Any, bundle: dict[str, Any], threshold: float = 0.5) -> Any:
    """Run churn predictions for a DataFrame of customer records."""
    import numpy as np

    X = preprocess_dataframe(df, bundle)
    probs = np.asarray(bundle["model"].predict(X, verbose=0)).reshape(-1)
    probs = np.clip(probs, 0.0, 1.0)

    results = df.copy()
    results["churn_probability"] = np.round(probs, 4)
    results["churn_percentage"] = np.round(probs * 100.0, 1)
    results["risk_level"] = [get_risk_level(float(p)) for p in probs]
    results["prediction"] = [
        "Likely to Churn" if float(p) >= threshold else "Likely to Stay" for p in probs
    ]
    return results


def predict_single(record: dict[str, Any], bundle: dict[str, Any], threshold: float = 0.5) -> dict[str, Any]:
    """Run churn prediction for a single customer dict."""
    import pandas as pd

    row_df = pd.DataFrame([record])
    result_df = predict_batch(row_df, bundle, threshold=threshold)
    prob = float(result_df["churn_probability"].iloc[0])
    risk_level = str(result_df["risk_level"].iloc[0])
    prediction = str(result_df["prediction"].iloc[0])

    return {
        "probability": prob,
        "percentage": prob * 100.0,
        "risk_level": risk_level,
        "will_churn": prob >= threshold,
        "prediction": prediction,
        "insights": build_churn_insights(record),
    }
