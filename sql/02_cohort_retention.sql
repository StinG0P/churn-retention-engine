WITH dedup_txns AS (
    SELECT
        txn_id,
        user_id,
        txn_date,
        amount_inr,
        status,
        ROW_NUMBER() OVER (
            PARTITION BY user_id, txn_date, amount_inr
            ORDER BY txn_id
        ) AS rn
    FROM transactions
    WHERE amount_inr > 0
),
clean_success_txns AS (
    SELECT
        user_id,
        SUBSTR(CAST(txn_date AS VARCHAR(10)), 1, 7) AS txn_month,
        CAST(SUBSTR(CAST(txn_date AS VARCHAR(10)), 1, 4) AS INTEGER) * 12
            + CAST(SUBSTR(CAST(txn_date AS VARCHAR(10)), 6, 2) AS INTEGER) AS txn_month_idx
    FROM dedup_txns
    WHERE rn = 1
      AND status = 'SUCCESS'
),
max_complete_month AS (
    SELECT MAX(txn_month_idx) - 1 AS max_complete_month_idx
    FROM clean_success_txns
),
user_cohorts AS (
    SELECT
        user_id,
        SUBSTR(CAST(signup_date AS VARCHAR(10)), 1, 7) AS cohort_month,
        CAST(SUBSTR(CAST(signup_date AS VARCHAR(10)), 1, 4) AS INTEGER) * 12
            + CAST(SUBSTR(CAST(signup_date AS VARCHAR(10)), 6, 2) AS INTEGER) AS cohort_month_idx
    FROM users
),
cohort_sizes AS (
    SELECT
        cohort_month,
        COUNT(DISTINCT user_id) AS cohort_size
    FROM user_cohorts
    GROUP BY cohort_month
),
cohort_activity AS (
    SELECT
        uc.cohort_month,
        (ct.txn_month_idx - uc.cohort_month_idx) AS month_number,
        COUNT(DISTINCT uc.user_id) AS active_users
    FROM user_cohorts uc
    INNER JOIN clean_success_txns ct
        ON uc.user_id = ct.user_id
    CROSS JOIN max_complete_month mcm
    WHERE ct.txn_month_idx >= uc.cohort_month_idx
      AND ct.txn_month_idx <= mcm.max_complete_month_idx
    GROUP BY uc.cohort_month, (ct.txn_month_idx - uc.cohort_month_idx)
),
retention_rates AS (
    SELECT
        ca.cohort_month,
        cs.cohort_size,
        ca.month_number,
        ROUND(CAST(100.0 * ca.active_users / NULLIF(cs.cohort_size, 0) AS NUMERIC), 1) AS retention_pct,
        FIRST_VALUE(ca.active_users) OVER (
            PARTITION BY ca.cohort_month
            ORDER BY ca.month_number
        ) AS m0_active_users
    FROM cohort_activity ca
    INNER JOIN cohort_sizes cs
        ON ca.cohort_month = cs.cohort_month
)
SELECT
    cohort_month,
    MAX(cohort_size) AS cohort_size,
    MAX(CASE WHEN month_number = 0 THEN retention_pct END) AS m0_pct,
    MAX(CASE WHEN month_number = 1 THEN retention_pct END) AS m1_pct,
    MAX(CASE WHEN month_number = 2 THEN retention_pct END) AS m2_pct,
    MAX(CASE WHEN month_number = 3 THEN retention_pct END) AS m3_pct,
    MAX(CASE WHEN month_number = 4 THEN retention_pct END) AS m4_pct,
    MAX(CASE WHEN month_number = 5 THEN retention_pct END) AS m5_pct,
    MAX(CASE WHEN month_number = 6 THEN retention_pct END) AS m6_pct,
    MAX(CASE WHEN month_number = 9 THEN retention_pct END) AS m9_pct,
    MAX(CASE WHEN month_number = 11 THEN retention_pct END) AS m11_pct
FROM retention_rates
GROUP BY cohort_month
ORDER BY cohort_month;
