"""Synthetic card-customer data: a customer table and 12 months of monthly activity per customer.

Churn (closing the card in the 3 months after the observation window) is driven by a latent risk that
mixes profile factors (tenure, fee, product holding, autopay) with behaviour. Churners tend to disengage
before they leave, with falling spend, more service calls and missed payments, but with noise. Some
churners show no warning signs, and some loyal customers look like churners.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CARD_TYPES = ["Classic", "Gold", "Platinum", "Business"]
FEES = {"Classic": 0, "Gold": 1_500, "Platinum": 5_000, "Business": 3_000}
CITY_TIERS = ["Tier 1", "Tier 2", "Tier 3"]
INCOME = ["<5L", "5-10L", "10-25L", "25L+"]


def generate(n: int = 12_000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    card = rng.choice(CARD_TYPES, n, p=[0.45, 0.3, 0.15, 0.1])
    income = rng.choice(INCOME, n, p=[0.3, 0.35, 0.25, 0.1])
    cust = pd.DataFrame({
        "customer_id": [f"CUST{i:06d}" for i in range(1, n + 1)],
        "age": rng.integers(21, 70, n),
        "city_tier": rng.choice(CITY_TIERS, n, p=[0.5, 0.3, 0.2]),
        "income_band": income,
        "card_type": card,
        "annual_fee": [FEES[c] for c in card],
        "tenure_months": np.clip(rng.gamma(2.2, 18, n).astype(int) + 1, 1, 240),
        "credit_limit": np.round(rng.choice([50_000, 100_000, 200_000, 400_000, 800_000], n, p=[0.3, 0.3, 0.2, 0.15, 0.05]), -3),
        "num_products": rng.choice([1, 2, 3, 4], n, p=[0.45, 0.3, 0.17, 0.08]),
        "autopay_enabled": (rng.random(n) < 0.55).astype(int),
        "reward_redemption_rate": np.round(rng.beta(2, 3, n), 3),
        "digital_active": (rng.random(n) < 0.7).astype(int),
    })

    fee_burden = cust.annual_fee / cust.income_band.map({"<5L": 3e5, "5-10L": 7.5e5, "10-25L": 1.7e6, "25L+": 3.5e6})
    z = (- 0.018 * np.minimum(cust.tenure_months, 120)
         + 1.1 * cust.tenure_months.between(10, 14) * (cust.annual_fee > 0)   # first annual-fee renewal
         + 40 * fee_burden
         - 0.4 * (cust.num_products - 1)
         - 0.6 * cust.autopay_enabled
         - 1.4 * cust.reward_redemption_rate
         - 0.35 * cust.digital_active
         + 0.25 * (cust.city_tier == "Tier 1")
         + 1.0 * ((cust.card_type == "Platinum") & (cust.reward_redemption_rate < 0.25))  # paying for benefits not used
         + rng.normal(0, 0.8, n))
    # calibrate the intercept so the portfolio churn rate is ~20%
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + np.exp(-(z + mid)))).mean() < 0.20 else (lo, mid)
    p = 1 / (1 + np.exp(-(z + lo)))
    churn = (rng.random(n) < p).astype(int)
    cust["churned"] = churn

    # Monthly activity: 12 months, month 1 = oldest, month 12 = most recent
    base_spend = cust.credit_limit * rng.uniform(0.08, 0.35, n)
    base_txn = rng.uniform(8, 45, n)
    warning = churn.astype(bool) & (rng.random(n) < 0.65)           # 65% of churners show warning signs
    false_alarm = (~churn.astype(bool)) & (rng.random(n) < 0.10)    # 10% of loyal customers dip temporarily
    onset = rng.integers(5, 10, n)                                  # month disengagement starts
    rows = []
    for m in range(1, 13):
        season = 1 + 0.15 * (m in (10, 11, 12))
        decay = np.where((warning | false_alarm) & (m >= onset), np.exp(-0.30 * (m - onset + 1)), 1.0)
        decay = np.where(false_alarm & (m >= onset), np.maximum(decay, 0.45), decay)
        spend = np.maximum(0, base_spend * season * decay * rng.lognormal(0, 0.35, n))
        spend = np.where(rng.random(n) < 0.03, 0, spend)  # occasional dormant month for anyone
        txns = np.round(base_txn * decay * rng.lognormal(0, 0.2, n)).astype(int)
        txns = np.where(spend == 0, 0, np.maximum(txns, 1))
        calls_lambda = 0.25 + np.where((warning | false_alarm) & (m >= onset - 1), 0.5, 0)
        late = rng.random(n) < (0.04 + np.where(warning & (m >= onset), 0.10, 0))
        util = np.clip((spend / cust.credit_limit) + rng.normal(0, 0.03, n), 0, 1.2)
        rows.append(pd.DataFrame({
            "customer_id": cust.customer_id, "month_index": m,
            "month": pd.Period("2025-08", "M") + (m - 1),
            "spend_amount": np.round(spend, 2), "txn_count": txns,
            "service_calls": rng.poisson(calls_lambda), "late_payment": late.astype(int),
            "utilization": np.round(util, 4)}))
    act = pd.concat(rows, ignore_index=True)
    act["month"] = act["month"].astype(str)
    return cust, act
