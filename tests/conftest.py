import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import generate_churn_data  # noqa: E402


@pytest.fixture(scope="session")
def small_df():
    return generate_churn_data(n_samples=500, random_state=0)
