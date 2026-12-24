WITH ref_bounds AS (
    SELECT
        (
            CAST(SUBSTR(CAST(MAX(txn_date) AS VARCHAR(10)), 1, 4) AS INTEGER) * 365
            + CAST(SUBSTR(CAST(MAX(txn_date) AS VARCHAR(10)), 6, 2) AS INTEGER) * 30
            + CAST(SUBSTR(CAST(MAX(txn_date) AS VARCHAR(10)), 9, 2) AS INTEGER)
        ) AS ref_day_idx
    FROM transactions
),
dedup_txns AS (
    SELECT
        txn_id,
        user_id,
        txn_date,
        amount_inr,
        payment_method,
        status,
        (
            CAST(SUBSTR(CAST(txn_date AS VARCHAR(10)), 1, 4) AS INTEGER) * 365
            + CAST(SUBSTR(CAST(txn_date AS VARCHAR(10)), 6, 2) AS INTEGER) * 30
            + CAST(SUBSTR(CAST(txn_date AS VARCHAR(10)), 9, 2) AS INTEGER)
        ) AS txn_day_idx,
        ROW_NUMBER() OVER (
            PARTITION BY user_id, txn_date, amount_inr
            ORDER BY txn_id
        ) AS rn
    FROM transactions
    WHERE amount_inr > 0
),
txn_agg AS (
    SELECT
        t.user_id,
        COUNT(*) AS total_txns,
        SUM(CASE WHEN t.status = 'SUCCESS' THEN 1 ELSE 0 END) AS successful_txns,
        SUM(CASE WHEN t.status = 'FAILED' THEN 1 ELSE 0 END) AS failed_txns,
        SUM(CASE WHEN t.status = 'REFUNDED' THEN 1 ELSE 0 END) AS refunded_txns,
        SUM(CASE WHEN t.status = 'SUCCESS' THEN t.amount_inr ELSE 0.0 END) AS total_spend_inr,
        SUM(
            CASE
                WHEN t.status = 'FAILED' AND (rb.ref_day_idx - t.txn_day_idx) <= 30
                THEN 1 ELSE 0
            END
        ) AS failed_payments_30d,
        SUM(
            CASE
                WHEN t.status = 'FAILED'
                 AND t.payment_method IN ('UPI', 'Card')
                 AND (rb.ref_day_idx - t.txn_day_idx) <= 30
                THEN 1 ELSE 0
            END
        ) AS failed_upi_card_30d,
        MIN(rb.ref_day_idx - t.txn_day_idx) AS days_since_last_txn
    FROM dedup_txns t
    CROSS JOIN ref_bounds rb
    WHERE t.rn = 1
    GROUP BY t.user_id
),
global_csat AS (
    SELECT COALESCE(AVG(csat_score), 3.5) AS fallback_csat
    FROM support_tickets
    WHERE csat_score IS NOT NULL
),
ticket_agg AS (
    SELECT
        st.user_id,
        COUNT(*) AS total_tickets,
        SUM(CASE WHEN st.category = 'Cancellation' THEN 1 ELSE 0 END) AS cancellation_tickets,
        SUM(CASE WHEN st.category = 'Billing' THEN 1 ELSE 0 END) AS billing_tickets,
        AVG(st.resolution_hours) AS avg_resolution_hours,
        MAX(st.resolution_hours) AS max_resolution_hours,
        AVG(COALESCE(st.csat_score, gc.fallback_csat)) AS avg_csat_score,
        SUM(CASE WHEN st.csat_score IS NULL THEN 1 ELSE 0 END) AS null_csat_tickets
    FROM support_tickets st
    CROSS JOIN global_csat gc
    GROUP BY st.user_id
),
activity_indexed AS (
    SELECT
        user_id,
        sessions_count,
        minutes_spent,
        core_feature_used,
        (
            CAST(SUBSTR(CAST(event_date AS VARCHAR(10)), 1, 4) AS INTEGER) * 365
            + CAST(SUBSTR(CAST(event_date AS VARCHAR(10)), 6, 2) AS INTEGER) * 30
            + CAST(SUBSTR(CAST(event_date AS VARCHAR(10)), 9, 2) AS INTEGER)
        ) AS event_day_idx
    FROM app_activity
),
activity_agg AS (
    SELECT
        a.user_id,
        COUNT(*) AS active_weeks_total,
        SUM(CASE WHEN (rb.ref_day_idx - a.event_day_idx) <= 30 THEN a.sessions_count ELSE 0 END) AS sessions_last_30d,
        SUM(
            CASE
                WHEN (rb.ref_day_idx - a.event_day_idx) > 30
                 AND (rb.ref_day_idx - a.event_day_idx) <= 60
                THEN a.sessions_count ELSE 0
            END
        ) AS sessions_prev_30d,
        SUM(CASE WHEN (rb.ref_day_idx - a.event_day_idx) <= 30 THEN a.minutes_spent ELSE 0.0 END) AS minutes_last_30d,
        SUM(
            CASE
                WHEN (rb.ref_day_idx - a.event_day_idx) > 30
                 AND (rb.ref_day_idx - a.event_day_idx) <= 60
                THEN a.minutes_spent ELSE 0.0
            END
        ) AS minutes_prev_30d,
        AVG(a.core_feature_used) AS core_feature_adoption_rate
    FROM activity_indexed a
    CROSS JOIN ref_bounds rb
    GROUP BY a.user_id
)
SELECT
    u.user_id,
    u.city_tier,
    u.plan_type,
    u.monthly_fee_inr,
    u.acquisition_channel,
    (
        rb.ref_day_idx - (
            CAST(SUBSTR(CAST(u.signup_date AS VARCHAR(10)), 1, 4) AS INTEGER) * 365
            + CAST(SUBSTR(CAST(u.signup_date AS VARCHAR(10)), 6, 2) AS INTEGER) * 30
            + CAST(SUBSTR(CAST(u.signup_date AS VARCHAR(10)), 9, 2) AS INTEGER)
        )
    ) AS tenure_days,
    COALESCE(ta.total_txns, 0) AS total_txns,
    COALESCE(ta.successful_txns, 0) AS successful_txns,
    COALESCE(ta.failed_txns, 0) AS failed_txns,
    COALESCE(ta.refunded_txns, 0) AS refunded_txns,
    ROUND(CAST(COALESCE(ta.total_spend_inr, 0.0) AS NUMERIC), 2) AS total_spend_inr,
    COALESCE(ta.failed_payments_30d, 0) AS failed_payments_30d,
    COALESCE(ta.failed_upi_card_30d, 0) AS failed_upi_card_30d,
    COALESCE(
        ROUND(
            CAST(
                1.0 * COALESCE(ta.failed_txns, 0) / NULLIF(COALESCE(ta.total_txns, 0), 0)
                AS NUMERIC
            ),
            4
        ),
        0.0
    ) AS payment_failure_rate,
    COALESCE(ta.days_since_last_txn, 365) AS days_since_last_txn,
    COALESCE(tk.total_tickets, 0) AS total_tickets,
    COALESCE(tk.cancellation_tickets, 0) AS cancellation_tickets,
    COALESCE(tk.billing_tickets, 0) AS billing_tickets,
    ROUND(CAST(COALESCE(tk.avg_resolution_hours, 0.0) AS NUMERIC), 2) AS avg_resolution_hours,
    ROUND(CAST(COALESCE(tk.max_resolution_hours, 0.0) AS NUMERIC), 2) AS max_resolution_hours,
    ROUND(CAST(COALESCE(tk.avg_csat_score, gc.fallback_csat) AS NUMERIC), 2) AS avg_csat_score,
    COALESCE(tk.null_csat_tickets, 0) AS null_csat_tickets,
    COALESCE(aa.active_weeks_total, 0) AS active_weeks_total,
    COALESCE(aa.sessions_last_30d, 0) AS sessions_last_30d,
    COALESCE(aa.sessions_prev_30d, 0) AS sessions_prev_30d,
    ROUND(
        CAST(
            1.0 * (COALESCE(aa.sessions_last_30d, 0) - COALESCE(aa.sessions_prev_30d, 0))
            / COALESCE(NULLIF(aa.sessions_prev_30d, 0), 1)
            AS NUMERIC
        ),
        4
    ) AS session_change_ratio,
    ROUND(CAST(COALESCE(aa.minutes_last_30d, 0.0) AS NUMERIC), 2) AS minutes_last_30d,
    ROUND(CAST(COALESCE(aa.minutes_prev_30d, 0.0) AS NUMERIC), 2) AS minutes_prev_30d,
    ROUND(CAST(COALESCE(aa.core_feature_adoption_rate, 0.0) AS NUMERIC), 4) AS core_feature_adoption_rate,
    u.churned_30d
FROM users u
CROSS JOIN ref_bounds rb
CROSS JOIN global_csat gc
LEFT JOIN txn_agg ta ON u.user_id = ta.user_id
LEFT JOIN ticket_agg tk ON u.user_id = tk.user_id
LEFT JOIN activity_agg aa ON u.user_id = aa.user_id
ORDER BY u.user_id;
