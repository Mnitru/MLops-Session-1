import pandas as pd
import pytest

from src.data import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    generate_churn_data,
    load_dataset,
    split_features_target,
)


def test_generation_is_deterministic():
    pd.testing.assert_frame_equal(generate_churn_data(300, 1), generate_churn_data(300, 1))


def test_schema_and_target(small_df):
    assert list(small_df.columns) == [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES, TARGET]
    assert set(small_df[TARGET].unique()) <= {0, 1}


def test_missing_values_only_in_expected_columns(small_df):
    with_missing = set(small_df.columns[small_df.isna().any()])
    assert with_missing <= {"monthly_charges", "internet_service", "payment_method"}


def test_split_features_target(small_df):
    X, y = split_features_target(small_df)
    assert TARGET not in X.columns
    assert len(X) == len(y) == len(small_df)


def test_split_rejects_missing_target(small_df):
    with pytest.raises(ValueError):
        split_features_target(small_df.drop(columns=[TARGET]))


def test_load_dataset_generates_file_when_absent(tmp_path):
    path = tmp_path / "raw" / "churn.csv"
    df = load_dataset(path, n_samples=100)
    assert path.exists()
    assert len(df) == 100
