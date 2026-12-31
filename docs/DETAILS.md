# Customer Churn Prediction – Customer Risk Analytics

A SQL and Python pipeline that flags credit-card customers at risk of closing their card. It uses **12,000 customer
records with 144,000 months of activity**. Features are engineered in SQL, four models are compared on precision,
recall, F1 and ROC-AUC, and the output is a risk-tiered list of customers for retention teams.

![ROC curves](../reports/roc_curves.png)

## 1. Problem

Churn is framed as a risk-monitoring problem. Using 12 months of behaviour (Aug 2025 – Jul 2026), the model predicts
which customers will close their card in the following 3 months, so that the highest-risk customers can be contacted first.
The portfolio churn rate is **20.3%**.

## 2. Pipeline

```
generate_data.py ─► SQLite: customers (12,000) + monthly_activity (144,000)
                       │
                       ▼
                  sql/features.sql  ── one row per customer: spend and transaction trend (last 3 vs prior 6 months),
                       │               inactive months, service calls, late payments, utilisation,
                       │               months since active, fee-to-spend ratio, profile fields
                       ▼
                  data checks (row counts, uniqueness, 12 months per customer, no nulls)
                       ▼
                  stratified 80/20 split ─► 4 models ─► decision threshold chosen on out-of-fold TRAIN predictions
                       ▼
                  test-set evaluation, lift table, age-band fairness check, at-risk customer list, charts
```

## 3. Results (held-out test set, 2,400 customers)

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Business rule (spend fell by half, or inactive 2+ months) | – | 0.881 | 0.840 | 0.514 | 0.638 | – |
| Logistic Regression (baseline model) | 0.47 | 0.895 | 0.833 | 0.605 | 0.701 | 0.842 |
| Decision Tree | 0.43 | 0.894 | 0.861 | 0.570 | 0.686 | 0.830 |
| **Random Forest** (grid-searched, 5-fold CV) | 0.45 | **0.898** | 0.879 | 0.578 | 0.697 | 0.850 |
| **Gradient Boosting** | 0.43 | **0.900** | **0.885** | 0.586 | **0.705** | **0.870** |

- **Random Forest:** 89.8% accuracy, 0.879 precision and ROC-AUC 0.850. Its F1 is **9.3% higher than the business-rule
  baseline**. It is roughly level with logistic regression on F1 (−0.5%), but ahead on precision and ROC-AUC.
- **Gradient Boosting** is the best model overall (F1 0.705, ROC-AUC 0.870).
- **Targeting:** with Random Forest, the top 10% of customers by score contain **47.5% of all churners**, a **4.75× lift**
  over random selection. The top 20% contain 67%.
- The most important drivers are falling transaction and spend trends, the latest utilisation, recent spend, tenure, and
  reward redemption (see [`reports/feature_importance.png`](../reports/feature_importance.png)).

Results at the default 0.5 threshold are in [`reports/model_comparison_threshold_0.5.csv`](../reports/model_comparison_threshold_0.5.csv).
Every number above is written by the pipeline to [`reports/metrics.json`](../reports/metrics.json).

**Why the models are close:** about 35% of churners in this data leave with no behavioural warning sign, and 10% of
loyal customers show a temporary dip. Those cases are hard for any model, so recall is capped at around 0.6 at
thresholds that keep precision above 0.83. The models were not tuned on the test set.

## 4. Responsible AI

- **Age is excluded** from the model inputs. Performance is checked by age band afterwards
  ([`reports/fairness_by_age_band.csv`](../reports/fairness_by_age_band.csv)). Recall ranges from 0.54 to 0.61 and precision
  from 0.83 to 0.93 across the bands, with no band systematically disadvantaged.
- The decision threshold comes from out-of-fold predictions on the training set. The test set is used once, for final reporting.
- All data is **synthetic**, so no customer data is used.

## 5. Outputs (`reports/`)

| File | Contents |
|---|---|
| `metrics.json` | All metrics, the chosen thresholds, RF hyper-parameters, uplift figures and data checks |
| `model_comparison.csv` | Test metrics and the confusion counts per model |
| `lift_table.csv` | Decile lift and cumulative capture for Random Forest |
| `at_risk_customers.csv` | Test customers ranked by churn probability, with risk tier (Low / Medium / High / Very High) and key drivers |
| `fairness_by_age_band.csv` | Actual vs predicted churn rate, recall and precision by age band |
| `roc_curves.png`, `feature_importance.png`, `confusion_matrix.png` | Charts |

## 6. How to run

```bash
pip install -r requirements.txt
python -m churn.pipeline                       # ~1.5 minutes; writes everything in reports/
python -m churn.pipeline --n 50000 --seed 7    # larger or different population
python -m churn.pipeline --db churn.db         # also keep the raw SQLite tables
python -m pytest -q                            # data, SQL-vs-Pandas feature checks, threshold and lift logic
```

## 7. Structure

```
churn/generate_data.py   synthetic customers and monthly activity with a calibrated ~20% churn rate
churn/pipeline.py        SQLite load, SQL features, models, threshold selection, evaluation, outputs
sql/features.sql         feature engineering query
tests/test_pipeline.py   unit tests, including SQL features re-computed in Pandas
reports/                 outputs from the default run (seed 42)
```

## 8. Earlier version

The first version of this project (a Streamlit telecom churn app, `tt.py`) is kept in [`legacy/`](../legacy) with its original README.
