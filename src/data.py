"""Dataset generation and loading.

    python -m src.data                      # writes data/raw/churn.csv (2000 rows, seed 42)
    python -m src.data --rows 5000 --seed 7 --out data/raw/churn_big.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 42
DEFAULT_PATH = Path("data/raw/churn.csv")

TARGET = "churn"
NUMERIC_FEATURES = ["age", "tenure_months", "monthly_charges"]
CATEGORICAL_FEATURES = ["contract", "internet_service", "payment_method", "paperless_billing"]


def generate_churn_data(n_samples: int = 2000, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a deterministic, synthetic telecom churn dataset."""
    rng = np.random.default_rng(random_state)

    age = rng.integers(18, 80, n_samples)
    tenure = rng.integers(0, 73, n_samples)
    monthly_charges = np.clip(rng.normal(70, 22, n_samples), 18, 130)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n_samples, p=[0.55, 0.25, 0.20]
    )
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n_samples, p=[0.35, 0.50, 0.15]
    )
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_samples,
        p=[0.35, 0.15, 0.25, 0.25],
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n_samples, p=[0.65, 0.35])

    # Synthetic churn mechanism: month-to-month contracts and short tenure
    # increase churn probability. This is a teaching dataset, not real evidence.
    logit = (
        -1.35
        + 1.05 * (contract == "Month-to-month")
        - 0.035 * tenure
        + 0.012 * (monthly_charges - 70)
        + 0.30 * (payment_method == "Electronic check")
        + 0.18 * (internet_service == "Fiber optic")
        + 0.15 * (paperless_billing == "Yes")
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probability)

    df = pd.DataFrame(
        {
            "age": age,
            "tenure_months": tenure,
            "monthly_charges": monthly_charges.round(2),
            "contract": contract,
            "internet_service": internet_service,
            "payment_method": payment_method,
            "paperless_billing": paperless_billing,
            TARGET: churn,
        }
    )

    # Introduce a small number of missing feature values for data-quality work.
    for col in ["monthly_charges", "internet_service", "payment_method"]:
        mask = rng.random(n_samples) < 0.025
        df.loc[mask, col] = np.nan

    return df


def save_dataset(df: pd.DataFrame, path: str | Path = DEFAULT_PATH) -> Path:
    """Write the dataset to CSV, creating parent folders if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_dataset(
    path: str | Path = DEFAULT_PATH,
    n_samples: int = 2000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Load the CSV if it exists, otherwise generate it and save it first."""
    path = Path(path)
    if not path.exists():
        save_dataset(generate_churn_data(n_samples, random_state), path)
    return pd.read_csv(path)


def split_features_target(
    df: pd.DataFrame, target: str = TARGET
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the features X from the target y."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found")
    return df.drop(columns=[target]), df[target]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic churn dataset.")
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()

    df = generate_churn_data(args.rows, args.seed)
    path = save_dataset(df, args.out)
    print(f"Wrote {len(df)} rows to {path} (churn rate: {df[TARGET].mean():.1%})")


if __name__ == "__main__":
    main()
