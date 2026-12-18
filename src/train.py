"""Reproducible training script for the Customer Churn ANN model.

Fixes issues present in the original notebook:
- Splits train/test BEFORE fitting encoders/scaler (prevents data leakage).
- Bundles preprocessing into a single ``ColumnTransformer`` (``preprocessor.joblib``).
- Saves the model in the native Keras format (``model.keras``).
- Fixes the TensorBoard log timestamp format (``%Y%m%d-%H%M%S``).
- Logs comprehensive classification metrics (Accuracy, Precision, Recall, F1, ROC-AUC).

Usage:
    python -m src.train
    python -m src.train --data data/Churn_Modelling.csv --artifacts artifacts --epochs 100
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

from src.predict import ARTIFACTS_DIR, NUMERIC_COLUMNS, PROJECT_ROOT

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "Churn_Modelling.csv"
DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname"]
TARGET_COLUMN = "Exited"


def build_preprocessor():
    """Create a leak-free ColumnTransformer for the churn dataset."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLUMNS),
            (
                "gender",
                OrdinalEncoder(
                    categories=[["Female", "Male"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ["Gender"],
            ),
            (
                "geo",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["Geography"],
            ),
        ],
        remainder="drop",
    )


def build_model(input_dim: int, learning_rate: float = 0.005):
    """Build and compile the Sequential ANN classifier."""
    import tensorflow as tf
    from tensorflow.keras.layers import Dense, Dropout, Input
    from tensorflow.keras.models import Sequential

    model = Sequential(
        [
            Input(shape=(input_dim,)),
            Dense(64, activation="relu"),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dropout(0.2),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 0.005,
    test_size: float = 0.2,
    random_state: int = 42,
    tensorboard_logs: bool = False,
) -> dict:
    """Train, evaluate, and save the churn model and preprocessor."""
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.callbacks import EarlyStopping, TensorBoard

    data_path = Path(data_path)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    model = build_model(input_dim=X_train_t.shape[1], learning_rate=learning_rate)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
    ]
    if tensorboard_logs:
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        log_dir = PROJECT_ROOT / "logs" / "fit" / timestamp
        callbacks.append(TensorBoard(log_dir=str(log_dir), histogram_freq=1))

    history = model.fit(
        X_train_t,
        y_train,
        validation_data=(X_test_t, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    y_prob = np.asarray(model.predict(X_test_t, verbose=0)).reshape(-1)
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "model_format": "keras",
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "epochs_run": int(len(history.history["loss"])),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    model.save(artifacts_dir / "model.keras")
    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nSaved artifacts to:", artifacts_dir)
    print(json.dumps(metrics, indent=2))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Customer Churn ANN model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to Churn_Modelling.csv")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR, help="Output directory for artifacts")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--learning-rate", type=float, default=0.005, help="Adam learning rate")
    parser.add_argument("--tensorboard", action="store_true", help="Enable TensorBoard logging")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_path=args.data,
        artifacts_dir=args.artifacts,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        tensorboard_logs=args.tensorboard,
    )
