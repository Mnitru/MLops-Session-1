import json

import joblib

from src.data import TARGET, generate_churn_data, save_dataset
from src.train import split, train


def test_split_is_stratified(small_df):
    X, y = small_df.drop(columns=[TARGET]), small_df[TARGET]
    _, _, y_train, y_test = split(X, y)
    assert abs(y_train.mean() - y_test.mean()) < 0.02
    assert len(y_test) == round(0.2 * len(y))


def test_train_saves_pipeline_and_metrics(tmp_path):
    data_path = save_dataset(generate_churn_data(600, 3), tmp_path / "churn.csv")
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"

    report = train(data_path, model_path, metrics_path)

    assert model_path.exists() and metrics_path.exists()
    assert json.loads(metrics_path.read_text())["metrics"] == report["metrics"]
    for name in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        assert 0.0 <= report["metrics"][name] <= 1.0
    assert report["metrics"]["roc_auc"] > 0.6  # clearly better than random ranking


def test_saved_pipeline_predicts_on_raw_rows(tmp_path):
    df = generate_churn_data(600, 4)
    data_path = save_dataset(df, tmp_path / "churn.csv")
    model_path = tmp_path / "model.joblib"
    train(data_path, model_path, tmp_path / "metrics.json")

    model = joblib.load(model_path)
    proba = model.predict_proba(df.drop(columns=[TARGET]).head(5))[:, 1]
    assert proba.shape == (5,)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_training_is_reproducible(tmp_path):
    data_path = save_dataset(generate_churn_data(600, 5), tmp_path / "churn.csv")
    r1 = train(data_path, tmp_path / "m1.joblib", tmp_path / "m1.json")
    r2 = train(data_path, tmp_path / "m2.joblib", tmp_path / "m2.json")
    assert r1["metrics"] == r2["metrics"]
