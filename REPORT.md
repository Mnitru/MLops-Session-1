# Session 1 report – Customer churn baseline

**Data.** Synthetic telecom dataset, 2,000 customers, 7 features, seed 42. Churn rate 18.8 % (375 churners): the classes are imbalanced. About 2.5–3 % of values are missing in `monthly_charges`, `internet_service` and `payment_method`.
**Setup.** Stratified 80/20 split (`random_state=42`): 1,600 train / 400 test, churn rate 18.8 % in both. One scikit-learn `Pipeline`: median imputation + standard scaling (numeric), most-frequent imputation + one-hot encoding with `handle_unknown="ignore"` (categorical), then `LogisticRegression(max_iter=1000)`. The fitted pipeline is saved to `models/churn_pipeline.joblib`.

## Test-set metrics (threshold 0.5)

| Accuracy | Precision | Recall | F1 | ROC-AUC | Majority-class accuracy |
|---|---|---|---|---|---|
| 0.803 | 0.300 | 0.040 | 0.071 | **0.767** | 0.812 |

Confusion matrix: TN 318, FP 7, FN 72, **TP 3**. The model ranks customers clearly better than chance (ROC-AUC 0.77), but at the default 0.5 threshold it flags only 10 customers and finds 3 of the 75 churners. Its accuracy is even below a model that always predicts "stays". A lower threshold fits the business better: at 0.3, recall is 0.51 and precision 0.46 (82 customers contacted); at 0.2, recall is 0.76 and precision 0.34.

**Why accuracy alone is misleading.** With 81 % of customers staying, "nobody churns" already scores 81 % while being useless for retention. Accuracy is dominated by the majority class; recall, precision, F1 and ROC-AUC describe the churn class, which is the one we act on.

## Answers to the questions

**Numeric vs categorical features.** Numeric: `age`, `tenure_months`, `monthly_charges`. Categorical: `contract`, `internet_service`, `payment_method`, `paperless_billing`.

**Why split before fitting preprocessing?** Imputation medians, scaling means/standard deviations and the one-hot categories are *learned* from data. Fitted on the full dataset, they would contain information from the test rows (data leakage), so the test score would be optimistic and would not reflect performance on truly new customers. Putting the steps in a `Pipeline` fitted on `X_train` only prevents this.

**Purpose of `handle_unknown="ignore"`.** At prediction time a category never seen in training (e.g. a new contract type) is encoded as all zeros instead of raising an error, so the deployed pipeline keeps working on new data.

**Consequences of low recall / low precision in a churn campaign.** *Low recall:* many customers who will leave are not contacted, so the company loses them and their revenue without even trying to keep them. *Low precision:* many contacted customers would have stayed anyway; the retention budget (calls, discounts) is wasted on them, discounts reduce margin on loyal customers, and unnecessary contacts can annoy them. The right trade-off (the threshold) depends on the cost of a contact versus the value of a saved customer.

**Reproducibility.** Fixed seeds, pinned versions in `requirements.txt`, all preprocessing saved with the model, and two commands (`python -m src.data`, `python -m src.train`) rebuild the data, the model and these metrics (`models/metrics.json`). 14 unit tests (`python -m pytest`) cover data generation, preprocessing and training.
