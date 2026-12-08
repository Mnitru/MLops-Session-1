import numpy as np
import pandas as pd

from src.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, split_features_target
from src.features import build_preprocessor, get_feature_types


def test_feature_types(small_df):
    X, _ = split_features_target(small_df)
    numeric, categorical = get_feature_types(X)
    assert numeric == NUMERIC_FEATURES
    assert categorical == CATEGORICAL_FEATURES


def test_preprocessor_removes_missing_values(small_df):
    X, _ = split_features_target(small_df)
    Xt = build_preprocessor().fit_transform(X)
    dense = Xt.toarray() if hasattr(Xt, "toarray") else Xt
    assert not np.isnan(dense).any()


def test_unknown_category_is_ignored(small_df):
    X, _ = split_features_target(small_df)
    prep = build_preprocessor().fit(X)
    new = X.head(1).copy()
    new["contract"] = "Three year"  # never seen during fit
    out = prep.transform(new)
    assert out.shape[1] == prep.transform(X.head(1)).shape[1]


def test_scaled_numeric_columns_are_centered(small_df):
    X, _ = split_features_target(small_df)
    prep = build_preprocessor().fit(X)
    Xt = prep.transform(X)
    dense = Xt.toarray() if hasattr(Xt, "toarray") else Xt
    numeric_block = pd.DataFrame(dense[:, : len(NUMERIC_FEATURES)])
    assert np.allclose(numeric_block.mean(), 0, atol=1e-8)
