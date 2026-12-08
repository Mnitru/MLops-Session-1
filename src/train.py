"""Train the baseline churn model and save the complete fitted pipeline.

    python -m src.train
    python -m src.train --data data/raw/churn.csv --model-out models/churn_pipeline.joblib
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import DEFAULT_PATH, RANDOM_STATE, TARGET, load_dataset, split_features_target
from src.evaluate import compute_metrics, confusion, majority_baseline_accuracy
from src.features import build_preprocessor, get_feature_types

TEST_SIZE = 0.20
MODEL_PATH = Path("models/churn_pipeline.joblib")
METRICS_PATH = Path("models/metrics.json")


def build_model(numeric: list[str], categorical: list[str], random_state: int = RANDOM_STATE):
    """Preprocessing + Logistic Regression in a single pipeline."""
    return Pipeline(
        [
            ("preprocess", build_preprocessor(numeric, categorical)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )


def split(X, y, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """Stratified train/test split, done before any preprocessing is fitted."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def train(
    data_path: str | Path = DEFAULT_PATH,
    model_path: str | Path = MODEL_PATH,
    metrics_path: str | Path = METRICS_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Load data, split, fit the pipeline, evaluate it and save pipeline + metrics."""
    df = load_dataset(data_path, random_state=random_state)
    X, y = split_features_target(df, TARGET)
    X_train, X_test, y_train, y_test = split(X, y, test_size, random_state)

    numeric, categorical = get_feature_types(X_train)
    model = build_model(numeric, categorical, random_state)
    model.fit(X_train, y_train)

    report = {
        "n_train": len(X_train),
        "n_test": len(X_test),
        "churn_rate_test": float(y_test.mean()),
        "majority_baseline_accuracy": majority_baseline_accuracy(y_test),
        "metrics": compute_metrics(model, X_test, y_test),
        "confusion_matrix": confusion(model, X_test, y_test),
    }

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the churn baseline.")
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--model-out", type=Path, default=MODEL_PATH)
    parser.add_argument("--metrics-out", type=Path, default=METRICS_PATH)
    args = parser.parse_args()

    report = train(args.data, args.model_out, args.metrics_out)
    print(f"Pipeline saved to {args.model_out}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
