import numpy as np
import pandas as pd

from churn.generate_data import generate
from churn.pipeline import best_threshold, data_checks, lift_table, load_sql


def test_generated_shapes_and_churn_rate():
    cust, act = generate(2_000, seed=1)
    assert len(cust) == 2_000 and len(act) == 2_000 * 12
    assert 0.15 <= cust.churned.mean() <= 0.25


def test_sql_features_one_row_per_customer():
    cust, act = generate(1_000, seed=2)
    feats = load_sql(cust, act)
    checks = data_checks(cust, act, feats)
    assert checks["feature_rows"] == 1_000 and checks["nulls_in_features"] == 0
    assert feats.customer_id.is_unique


def test_sql_features_match_pandas():
    cust, act = generate(500, seed=3)
    feats = load_sql(cust, act).set_index("customer_id")
    last3 = act[act.month_index >= 10].groupby("customer_id").spend_amount.sum() / 3
    calls = act[act.month_index >= 7].groupby("customer_id").service_calls.sum()
    late = act.groupby("customer_id").late_payment.sum()
    assert np.allclose(feats.avg_spend_last3, last3.reindex(feats.index).round(2), atol=0.01)
    assert (feats.service_calls_6m == calls.reindex(feats.index)).all()
    assert (feats.late_payments_12m == late.reindex(feats.index)).all()


def test_churners_disengage_on_average():
    cust, act = generate(3_000, seed=4)
    feats = load_sql(cust, act)
    g = feats.groupby("churned").spend_trend_ratio.median()
    assert g[1] < g[0]


def test_threshold_and_lift():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1_000)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.15, 1_000), 0, 1)
    t = best_threshold(y, p)
    assert 0.1 <= t <= 0.7
    lt = lift_table(y, p)
    assert len(lt) == 10 and lt.cum_capture.iloc[-1] == 1.0
    assert lt.lift.iloc[0] > 1
