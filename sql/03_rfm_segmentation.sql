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
ref_bounds AS (
    SELECT
        MAX(txn_date) AS max_txn_date,
        (
            CAST(SUBSTR(CAST(MAX(txn_date) AS VARCHAR(10)), 1, 4) AS INTEGER) * 365
            + CAST(SUBSTR(CAST(MAX(txn_date) AS VARCHAR(10)), 6, 2) AS INTEGER) * 30
            + CAST(SUBSTR(CAST(MAX(txn_date) AS VARCHAR(10)), 9, 2) AS INTEGER)
        ) AS max_day_idx
    FROM dedup_txns
    WHERE rn = 1
),
user_rfm_raw AS (
    SELECT
        u.user_id,
        u.churned_30d,
        COALESCE(
            rb.max_day_idx - (
                CAST(SUBSTR(CAST(MAX(t.txn_date) AS VARCHAR(10)), 1, 4) AS INTEGER) * 365
                + CAST(SUBSTR(CAST(MAX(t.txn_date) AS VARCHAR(10)), 6, 2) AS INTEGER) * 30
                + CAST(SUBSTR(CAST(MAX(t.txn_date) AS VARCHAR(10)), 9, 2) AS INTEGER)
            ),
            365
        ) AS recency_days,
        COUNT(t.txn_id) AS frequency,
        COALESCE(SUM(t.amount_inr), 0.0) AS monetary_inr
    FROM users u
    CROSS JOIN ref_bounds rb
    LEFT JOIN dedup_txns t
        ON u.user_id = t.user_id
       AND t.rn = 1
       AND t.status = 'SUCCESS'
    GROUP BY u.user_id, u.churned_30d, rb.max_day_idx
),
rfm_scored AS (
    SELECT
        user_id,
        churned_30d,
        recency_days,
        frequency,
        monetary_inr,
        NTILE(4) OVER (ORDER BY recency_days DESC) AS r_score,
        NTILE(4) OVER (ORDER BY frequency ASC) AS f_score,
        NTILE(4) OVER (ORDER BY monetary_inr ASC) AS m_score
    FROM user_rfm_raw
),
rfm_segmented AS (
    SELECT
        *,
        CASE
            WHEN r_score >= 3 AND f_score >= 3 AND m_score >= 3 THEN 'Champions'
            WHEN f_score >= 3 AND r_score >= 2 THEN 'Loyal'
            WHEN r_score >= 3 AND f_score <= 2 THEN 'Potential Loyalist'
            WHEN r_score <= 2 AND (f_score >= 3 OR m_score >= 3) THEN 'At Risk'
            ELSE 'Hibernating'
        END AS segment
    FROM rfm_scored
)
SELECT
    segment,
    COUNT(*) AS user_count,
    ROUND(CAST(100.0 * COUNT(*) / SUM(COUNT(*)) OVER () AS NUMERIC), 2) AS user_pct,
    ROUND(CAST(AVG(recency_days) AS NUMERIC), 1) AS avg_recency_days,
    ROUND(CAST(AVG(frequency) AS NUMERIC), 2) AS avg_frequency,
    ROUND(CAST(AVG(monetary_inr) AS NUMERIC), 2) AS avg_monetary_inr,
    ROUND(CAST(100.0 * AVG(churned_30d) AS NUMERIC), 2) AS churn_rate_pct
FROM rfm_segmented
GROUP BY segment
ORDER BY avg_monetary_inr DESC;
