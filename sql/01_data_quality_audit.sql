WITH duplicate_groups AS (
    SELECT
        user_id,
        txn_date,
        amount_inr,
        COUNT(*) AS grp_count
    FROM transactions
    GROUP BY user_id, txn_date, amount_inr
    HAVING COUNT(*) > 1
),
txn_totals AS (
    SELECT COUNT(*) AS total_rows FROM transactions
),
ticket_totals AS (
    SELECT COUNT(*) AS total_rows FROM support_tickets
),
activity_totals AS (
    SELECT COUNT(*) AS total_rows FROM app_activity
),
dup_txns AS (
    SELECT
        'duplicate_transactions' AS check_name,
        'transactions' AS table_name,
        COALESCE(SUM(grp_count - 1), 0) AS issue_count,
        (SELECT total_rows FROM txn_totals) AS total_rows
    FROM duplicate_groups
),
bad_amounts AS (
    SELECT
        'non_positive_txn_amount' AS check_name,
        'transactions' AS table_name,
        SUM(CASE WHEN amount_inr <= 0 THEN 1 ELSE 0 END) AS issue_count,
        COUNT(*) AS total_rows
    FROM transactions
),
null_csat AS (
    SELECT
        'null_csat_score' AS check_name,
        'support_tickets' AS table_name,
        SUM(CASE WHEN csat_score IS NULL THEN 1 ELSE 0 END) AS issue_count,
        (SELECT total_rows FROM ticket_totals) AS total_rows
    FROM support_tickets
),
bad_activity AS (
    SELECT
        'non_positive_session_or_minutes' AS check_name,
        'app_activity' AS table_name,
        SUM(CASE WHEN sessions_count <= 0 OR minutes_spent <= 0 THEN 1 ELSE 0 END) AS issue_count,
        (SELECT total_rows FROM activity_totals) AS total_rows
    FROM app_activity
),
combined AS (
    SELECT * FROM dup_txns
    UNION ALL
    SELECT * FROM bad_amounts
    UNION ALL
    SELECT * FROM null_csat
    UNION ALL
    SELECT * FROM bad_activity
)
SELECT
    check_name,
    table_name,
    COALESCE(issue_count, 0) AS issue_count,
    total_rows,
    ROUND(CAST(100.0 * COALESCE(issue_count, 0) / NULLIF(total_rows, 0) AS NUMERIC), 2) AS issue_pct,
    CASE
        WHEN COALESCE(issue_count, 0) = 0 THEN 'PASS'
        ELSE 'WARN'
    END AS status
FROM combined
ORDER BY issue_pct DESC;
