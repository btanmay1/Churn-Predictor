-- Feature engineering for churn prediction (SQLite).
-- Observation window: 12 months of activity (month_index 1..12). Label: closed card in the next 3 months.
-- One row per customer.

WITH win AS (
  SELECT customer_id,
         AVG(spend_amount)                                                          AS avg_spend_12m,
         SUM(CASE WHEN month_index BETWEEN 10 AND 12 THEN spend_amount END) / 3.0   AS avg_spend_last3,
         SUM(CASE WHEN month_index BETWEEN 4  AND 9  THEN spend_amount END) / 6.0   AS avg_spend_prev6,
         SUM(CASE WHEN month_index BETWEEN 10 AND 12 THEN txn_count END)            AS txn_count_last3,
         SUM(CASE WHEN month_index BETWEEN 4  AND 9  THEN txn_count END) / 2.0      AS txn_count_prev6_per3,
         SUM(CASE WHEN month_index BETWEEN 7  AND 12 AND spend_amount = 0 THEN 1 ELSE 0 END) AS inactive_months_6m,
         SUM(CASE WHEN month_index BETWEEN 7  AND 12 THEN service_calls ELSE 0 END) AS service_calls_6m,
         SUM(late_payment)                                                          AS late_payments_12m,
         SUM(CASE WHEN month_index BETWEEN 10 AND 12 THEN late_payment ELSE 0 END)  AS late_payments_3m,
         AVG(utilization)                                                           AS avg_utilization,
         MAX(CASE WHEN month_index = 12 THEN utilization END)                       AS last_utilization,
         MAX(CASE WHEN spend_amount > 0 THEN month_index END)                       AS last_active_month
  FROM monthly_activity
  GROUP BY customer_id
)
SELECT c.customer_id,
       c.age, c.city_tier, c.income_band, c.card_type, c.annual_fee, c.tenure_months, c.credit_limit,
       c.num_products, c.autopay_enabled, c.reward_redemption_rate, c.digital_active,
       ROUND(w.avg_spend_12m, 2)                                                    AS avg_spend_12m,
       ROUND(w.avg_spend_last3, 2)                                                  AS avg_spend_last3,
       ROUND(COALESCE(w.avg_spend_last3 / NULLIF(w.avg_spend_prev6, 0), 0), 4)      AS spend_trend_ratio,
       ROUND(COALESCE(w.txn_count_last3 / NULLIF(w.txn_count_prev6_per3, 0), 0), 4) AS txn_trend_ratio,
       w.inactive_months_6m,
       w.service_calls_6m,
       w.late_payments_12m,
       w.late_payments_3m,
       ROUND(w.avg_utilization, 4)                                                  AS avg_utilization,
       ROUND(w.last_utilization, 4)                                                 AS last_utilization,
       12 - COALESCE(w.last_active_month, 0)                                        AS months_since_active,
       ROUND(c.annual_fee * 1.0 / NULLIF(w.avg_spend_12m * 12, 0), 5)               AS fee_to_spend_ratio,
       c.churned
FROM customers c
JOIN win w ON w.customer_id = c.customer_id
ORDER BY c.customer_id;
