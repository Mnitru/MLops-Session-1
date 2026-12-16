# Customer Churn Prediction – MLOps Session 1

A telecom provider wants to find customers who are likely to leave. This project trains a
first **Logistic Regression baseline** on a synthetic churn dataset and organises the work as
a small, reproducible Python project (instead of a notebook only).

## Project structure

```text
customer-churn-mlops/
├── data/raw/                 # churn.csv is generated here (not committed)
├── notebooks/
│   └── session1_lab.ipynb    # Lab 1: exploration + baseline, with outputs
├── src/
│   ├── data.py               # dataset generation, loading, X / y split
│   ├── features.py           # preprocessing (imputation, scaling, one-hot)
│   ├── train.py              # split, fit, save the full pipeline (joblib)
│   └── evaluate.py           # accuracy, precision, recall, F1, ROC-AUC
├── models/                   # churn_pipeline.joblib (committed) + metrics.json
├── tests/                    # pytest unit tests
├── REPORT.md                 # one-page report: metrics + answers
├── requirements.txt
└── README.md
```

## Setup

Python 3.10+ is required (developed with Python 3.12).

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

All commands are run from the project root, with the virtual environment activated.

```bash
# 1. Generate the dataset -> data/raw/churn.csv (2000 rows, seed 42)
python -m src.data

# 2. Train the baseline and save the fitted pipeline
#    -> models/churn_pipeline.joblib and models/metrics.json
python -m src.train

# 3. Run the tests
python -m pytest
```

`python -m src.train` also generates the dataset automatically if `data/raw/churn.csv` is missing.

### Use the saved pipeline

The saved object contains the preprocessing **and** the model, so it accepts raw rows:

```python
import joblib
import pandas as pd

model = joblib.load("models/churn_pipeline.joblib")
customer = pd.DataFrame([{
    "age": 35, "tenure_months": 3, "monthly_charges": 95.0,
    "contract": "Month-to-month", "internet_service": "Fiber optic",
    "payment_method": "Electronic check", "paperless_billing": "Yes",
}])
print(model.predict_proba(customer)[:, 1])   # probability of churn
```

### Notebook

```bash
jupyter notebook notebooks/session1_lab.ipynb
```

## Reproducibility choices

- Fixed seed (`random_state=42`) for data generation, the split and the model.
- Stratified 80/20 train/test split, done **before** fitting any preprocessing.
- All preprocessing lives inside one scikit-learn `Pipeline`, fitted on the training split only.
- Library versions are pinned in `requirements.txt`.
- The data is not committed: it is rebuilt by the two commands above. The fitted pipeline
  `models/churn_pipeline.joblib` is committed (the lab asks for it); retraining gives the same
  file byte for byte.
