# Customer Churn Prediction

**Finds the credit card customers most likely to leave, so a business can call them first.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square) ![SQL](https://img.shields.io/badge/SQL-CC2927?style=flat-square) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square) ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square)

## Why it is useful

```mermaid
pie showData
    title Where the leaving customers are, by model score
    "Top 10% of customers" : 47.5
    "Everyone else" : 52.5
```

Calling only the **top 10%** reaches **47.5% of all customers who leave**. That is 4.75 times better than calling at random.

## How it works

```mermaid
flowchart LR
    A[12,000 customers<br/>144,000 months] --> B[Features<br/>in SQL]
    B --> C[Train 4 models]
    C --> D[Pick cut-off on<br/>training data only]
    D --> E[Test on 2,400<br/>unseen customers]
    E --> F[Ranked list of<br/>customers at risk]
```

## Which model won

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Simple business rule | 0.840 | 0.514 | 0.638 | – |
| Logistic Regression | 0.833 | 0.605 | 0.701 | 0.842 |
| Decision Tree | 0.861 | 0.570 | 0.686 | 0.830 |
| Random Forest | 0.879 | 0.578 | 0.697 | 0.850 |
| 🏆 **Gradient Boosting** | **0.885** | 0.586 | **0.705** | **0.870** |

| ROC curves | What drives churn |
|---|---|
| ![ROC curves](reports/roc_curves.png) | ![Feature importance](reports/feature_importance.png) |

## Run it

```bash
pip install -r requirements.txt
python -m churn.pipeline      # about 1.5 minutes, writes everything to reports/
python -m pytest -q
```

All data is synthetic. Age is left out of the model, and results are checked by age band.


📄 Rules, assumptions and full documentation: [docs/DETAILS.md](docs/DETAILS.md)
