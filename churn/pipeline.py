"""End-to-end churn pipeline: raw data -> SQLite -> SQL features -> 4 models -> evaluation -> risk-scored customers.

    python -m churn.pipeline
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .generate_data import generate

ROOT = Path(__file__).resolve().parent.parent
CATEGORICAL = ["city_tier", "income_band", "card_type"]
EXCLUDED = ["customer_id", "churned", "age"]  # age deliberately excluded from the model (see README: responsible AI)


def load_sql(cust: pd.DataFrame, act: pd.DataFrame, db_path: Path | str = ":memory:") -> pd.DataFrame:
    con = sqlite3.connect(str(db_path))
    cust.to_sql("customers", con, index=False, if_exists="replace")
    act.to_sql("monthly_activity", con, index=False, if_exists="replace")
    con.execute("CREATE INDEX IF NOT EXISTS ix_act ON monthly_activity(customer_id, month_index)")
    feats = pd.read_sql_query((ROOT / "sql" / "features.sql").read_text(), con)
    con.close()
    return feats.fillna({"fee_to_spend_ratio": 0})


def data_checks(cust: pd.DataFrame, act: pd.DataFrame, feats: pd.DataFrame) -> dict:
    checks = {
        "customers": len(cust),
        "activity_rows": len(act),
        "feature_rows": len(feats),
        "duplicate_customer_ids": int(cust.customer_id.duplicated().sum()),
        "months_per_customer_min": int(act.groupby("customer_id").size().min()),
        "nulls_in_features": int(feats.drop(columns=["fee_to_spend_ratio"]).isna().sum().sum()),
        "churn_rate": round(float(feats.churned.mean()), 4),
    }
    assert checks["feature_rows"] == checks["customers"], "feature table must have one row per customer"
    assert checks["duplicate_customer_ids"] == 0 and checks["months_per_customer_min"] == 12
    return checks


def models(numeric: list[str], seed: int) -> dict[str, Pipeline]:
    scaled = ColumnTransformer([("num", StandardScaler(), numeric),
                                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    raw = ColumnTransformer([("num", "passthrough", numeric),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    rf = GridSearchCV(Pipeline([("prep", raw), ("clf", RandomForestClassifier(random_state=seed, n_jobs=-1))]),
                      {"clf__n_estimators": [300], "clf__max_depth": [12, None], "clf__min_samples_leaf": [2, 5]},
                      scoring="f1", cv=cv, n_jobs=-1)
    return {
        "Logistic Regression (baseline)": Pipeline([("prep", scaled), ("clf", LogisticRegression(max_iter=2000))]),
        "Decision Tree": Pipeline([("prep", raw), ("clf", DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=seed))]),
        "Random Forest": rf,
        "Gradient Boosting": Pipeline([("prep", raw), ("clf", GradientBoostingClassifier(random_state=seed))]),
    }


def evaluate(y, proba, threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def best_threshold(y, proba) -> float:
    """Threshold that maximises F1 on out-of-fold TRAINING predictions (the test set is never used)."""
    grid = np.arange(0.10, 0.71, 0.01)
    return float(grid[int(np.argmax([f1_score(y, (proba >= t).astype(int)) for t in grid]))].round(2))


def lift_table(y: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "p": proba}).sort_values("p", ascending=False).reset_index(drop=True)
    d["decile"] = pd.qcut(d.index, 10, labels=range(1, 11))
    t = d.groupby("decile", observed=True).agg(customers=("y", "size"), churners=("y", "sum"), avg_score=("p", "mean"))
    t["churn_rate"] = t.churners / t.customers
    t["lift"] = t.churn_rate / d.y.mean()
    t["cum_capture"] = t.churners.cumsum() / d.y.sum()
    return t.reset_index().round(4)


def plots(out: Path, y_test, probas: dict, best_name: str, best_model, feature_names: list[str], cm) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
    SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.edgecolor": GRID, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for (name, p), c in zip(probas.items(), SERIES):
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, lw=2, color=c, label=f"{name}  (AUC {roc_auc_score(y_test, p):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=INK2)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves - test set", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(color=GRID, lw=0.6)
    fig.savefig(out / "roc_curves.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    clf = best_model.best_estimator_ if hasattr(best_model, "best_estimator_") else best_model
    imp = pd.Series(clf.named_steps["clf"].feature_importances_, index=feature_names).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.barh([n.replace("num__", "").replace("cat__", "") for n in imp.index], imp.values, color=SERIES[0], height=0.65)
    ax.set_title(f"Top 15 feature importances - {best_name}", loc="left", fontweight="bold")
    ax.set_xlabel("Mean decrease in impurity")
    ax.spines[["top", "right", "left"]].set_visible(False); ax.xaxis.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.savefig(out / "feature_importance.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=13, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks([0, 1], ["Retained", "Churned"]); ax.set_yticks([0, 1], ["Retained", "Churned"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix - {best_name}", loc="left", fontweight="bold", fontsize=9)
    fig.savefig(out / "confusion_matrix.png", dpi=140, bbox_inches="tight"); plt.close(fig)


def run(n: int = 12_000, seed: int = 42, out: Path = ROOT / "reports", db: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cust, act = generate(n, seed)
    feats = load_sql(cust, act, db or ":memory:")
    checks = data_checks(cust, act, feats)
    print(f"[data] {checks}")

    X = feats.drop(columns=EXCLUDED)
    y = feats.churned.to_numpy()
    numeric = [c for c in X.columns if c not in CATEGORICAL]
    X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(X, y, feats.customer_id, test_size=0.2, stratify=y, random_state=seed)

    results, results_default, probas, fitted, thresholds = {}, {}, {}, {}, {}
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    for name, m in models(numeric, seed).items():
        m.fit(X_tr, y_tr)
        est = m.best_estimator_ if hasattr(m, "best_estimator_") else m
        oof = cross_val_predict(clone(est), X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        thresholds[name] = best_threshold(y_tr, oof)
        p = m.predict_proba(X_te)[:, 1]
        probas[name], fitted[name] = p, m
        results_default[name] = evaluate(y_te, p, 0.5)
        results[name] = {"threshold": thresholds[name], **evaluate(y_te, p, thresholds[name])}
        print(f"[model] {name:32s} t={thresholds[name]:.2f} " + "  ".join(f"{k}={v:.3f}" for k, v in results[name].items() if isinstance(v, float) and k != "threshold"))

    # Business-rule baseline (no ML): flag if last-3-month spend fell below half of the prior run-rate, or card inactive 2+ months
    rule = ((X_te.spend_trend_ratio < 0.5) | (X_te.months_since_active >= 2)).astype(int).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y_te, rule).ravel()
    rule_metrics = {"accuracy": accuracy_score(y_te, rule), "precision": precision_score(y_te, rule), "recall": recall_score(y_te, rule),
                    "f1": f1_score(y_te, rule), "roc_auc": float("nan"), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}
    print("[rule]  Business-rule baseline           " + "  ".join(f"{k}={v:.3f}" for k, v in rule_metrics.items() if isinstance(v, float)))

    table = pd.DataFrame(results).T
    table_default = pd.DataFrame(results_default).T
    base = "Logistic Regression (baseline)"
    rf_name = "Random Forest"
    best_name = table.f1.idxmax()
    f1_uplift = (table.loc[rf_name, "f1"] - table_default.loc[base, "f1"]) / table_default.loc[base, "f1"]
    f1_uplift_tuned = (table.loc[rf_name, "f1"] - table.loc[base, "f1"]) / table.loc[base, "f1"]
    rf = fitted[rf_name]
    t_rf = thresholds[rf_name]

    # Responsible-AI check: model performance by age band (age is not a model input)
    test = feats.set_index("customer_id").loc[id_te]
    bands = pd.cut(test.age, [20, 30, 45, 60, 70], labels=["21-30", "31-45", "46-60", "61-70"])
    pred = (probas[rf_name] >= t_rf).astype(int)
    fairness = pd.DataFrame({"band": bands.values, "y": y_te, "pred": pred}).groupby("band", observed=True).apply(
        lambda g: pd.Series({"customers": len(g), "actual_churn_rate": g.y.mean(), "predicted_churn_rate": g.pred.mean(),
                             "recall": recall_score(g.y, g.pred, zero_division=0), "precision": precision_score(g.y, g.pred, zero_division=0)}),
        include_groups=False).round(4).reset_index()

    # Risk-scored at-risk list (test customers), with tiers for retention action
    scored = pd.DataFrame({"customer_id": id_te.values, "churn_probability": probas[rf_name].round(4), "actual_churned": y_te})
    scored["predicted_churn"] = (scored.churn_probability >= t_rf).astype(int)
    scored["risk_tier"] = pd.cut(scored.churn_probability, [-0.01, t_rf / 2, t_rf, 0.6, 1.0], labels=["Low", "Medium", "High", "Very High"])
    scored = scored.merge(feats[["customer_id", "card_type", "tenure_months", "spend_trend_ratio", "service_calls_6m",
                                 "late_payments_3m", "months_since_active"]], on="customer_id")
    scored.sort_values("churn_probability", ascending=False).to_csv(out / "at_risk_customers.csv", index=False)

    lift = lift_table(y_te, probas[rf_name])
    lift.to_csv(out / "lift_table.csv", index=False)
    fairness.to_csv(out / "fairness_by_age_band.csv", index=False)
    table.round(4).to_csv(out / "model_comparison.csv", index_label="model")
    table_default.round(4).to_csv(out / "model_comparison_threshold_0.5.csv", index_label="model")
    cm = confusion_matrix(y_te, (probas[rf_name] >= t_rf).astype(int))
    feat_names = list(rf.best_estimator_.named_steps["prep"].get_feature_names_out())
    plots(out, y_te, probas, rf_name, rf, feat_names, cm)

    summary = {
        "data_checks": checks,
        "train_size": int(len(y_tr)), "test_size": int(len(y_te)),
        "random_forest_best_params": rf.best_params_,
        "random_forest_cv_f1": round(float(rf.best_score_), 4),
        "decision_thresholds_from_oof_train": thresholds,
        "test_metrics_tuned_threshold": {k: {m: round(v, 4) if isinstance(v, float) else v for m, v in r.items()} for k, r in results.items()},
        "test_metrics_threshold_0.5": {k: {m: round(v, 4) if isinstance(v, float) else v for m, v in r.items()} for k, r in results_default.items()},
        "business_rule_baseline": {k: (round(v, 4) if isinstance(v, float) and v == v else v) for k, v in rule_metrics.items() if k != "roc_auc"},
        "rf_f1_uplift_vs_business_rule": round(float((table.loc[rf_name, "f1"] - rule_metrics["f1"]) / rule_metrics["f1"]), 4),
        "best_model_by_f1": best_name,
        "rf_tuned_f1_uplift_vs_default_logistic_baseline": round(float(f1_uplift), 4),
        "rf_tuned_f1_uplift_vs_tuned_logistic": round(float(f1_uplift_tuned), 4),
        "rf_top_decile_capture": float(lift.cum_capture.iloc[0]),
        "rf_top_decile_lift": float(lift.lift.iloc[0]),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    print("At 0.5 threshold:")
    print(table_default.round(3).to_string())
    print("At tuned thresholds:")
    print(table.round(3).to_string())
    print(f"\nRandom Forest params {rf.best_params_} | CV F1 {rf.best_score_:.3f}")
    print(f"RF (tuned) F1 vs default logistic baseline: {f1_uplift:+.1%} | vs tuned logistic: {f1_uplift_tuned:+.1%}")
    print(f"Top decile: {lift.cum_capture.iloc[0]:.1%} of churners captured, lift {lift.lift.iloc[0]:.2f}x")
    print(fairness.to_string(index=False))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=12_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--db", type=Path, help="persist raw tables to this SQLite file")
    a = ap.parse_args()
    run(a.n, a.seed, a.out, a.db)


if __name__ == "__main__":
    main()
