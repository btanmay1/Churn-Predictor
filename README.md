# Customer Churn Prediction

**Finds the credit card customers most likely to leave, so a business can call them first.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square) ![SQL](https://img.shields.io/badge/SQL-CC2927?style=flat-square) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square) ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square)

## Why it is useful

<p align="center"><img src="docs/diagrams/why-it-is-useful.png" alt="Why it is useful: " width="743"></p>

Calling only the **top 10%** reaches **47.5% of all customers who leave**. That is 4.75 times better than calling at random.

## How it works

<p align="center"><img src="docs/diagrams/how-it-works.png" alt="How it works: 12,000 customers 144,000 months, Features in SQL, Train 4 models, Pick cut-off on training data only, Test on 2,400 unseen customers, Ranked list of customers at risk" width="784"></p>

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
