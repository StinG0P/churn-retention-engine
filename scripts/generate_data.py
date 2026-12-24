from datetime import date, datetime, timedelta
import numpy as np
import pandas as pd
from sqlalchemy import (
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    text,
)
from sqlalchemy.engine import Engine

from src.database import get_engine

SEED = 42
N_USERS = 5000
REFERENCE_DATE = date(2026, 12, 22)
HISTORY_DAYS = 365

PLANS = {
    "Basic": 499.0,
    "Pro": 1499.0,
    "Enterprise": 3999.0,
}


def create_schema(engine: Engine) -> None:
    """Create the 4 relational tables, dropping existing ones for idempotency."""
    metadata = MetaData()

    Table(
        "users",
        metadata,
        Column("user_id", Integer, primary_key=True),
        Column("signup_date", Date, nullable=False),
        Column("city_tier", String(16), nullable=False),
        Column("plan_type", String(32), nullable=False),
        Column("monthly_fee_inr", Float, nullable=False),
        Column("acquisition_channel", String(32), nullable=False),
        Column("churned_30d", Integer, nullable=False),
    )

    Table(
        "transactions",
        metadata,
        Column("txn_id", Integer, primary_key=True),
        Column("user_id", Integer, ForeignKey("users.user_id"), nullable=False),
        Column("txn_date", Date, nullable=False),
        Column("amount_inr", Float, nullable=False),
        Column("payment_method", String(32), nullable=False),
        Column("status", String(16), nullable=False),
    )

    Table(
        "support_tickets",
        metadata,
        Column("ticket_id", Integer, primary_key=True),
        Column("user_id", Integer, ForeignKey("users.user_id"), nullable=False),
        Column("created_at", DateTime, nullable=False),
        Column("category", String(32), nullable=False),
        Column("resolution_hours", Float, nullable=False),
        Column("csat_score", Float, nullable=True),
    )

    Table(
        "app_activity",
        metadata,
        Column("event_id", Integer, primary_key=True),
        Column("user_id", Integer, ForeignKey("users.user_id"), nullable=False),
        Column("event_date", Date, nullable=False),
        Column("sessions_count", Integer, nullable=False),
        Column("minutes_spent", Float, nullable=False),
        Column("core_feature_used", Integer, nullable=False),
    )

    with engine.begin() as conn:
        for tbl in ("app_activity", "support_tickets", "transactions", "users"):
            conn.execute(text(f"DROP TABLE IF EXISTS {tbl}"))

    metadata.create_all(engine)


def generate_users(rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate 5,000 user records and a latent risk score per user."""
    user_ids = np.arange(1, N_USERS + 1)

    # Spread signups across 12 months, ensuring at least 35 days of history
    days_ago = rng.integers(35, HISTORY_DAYS + 1, size=N_USERS)
    signup_dates = [REFERENCE_DATE - timedelta(days=int(d)) for d in days_ago]

    city_tiers = rng.choice(["Tier-1", "Tier-2", "Tier-3"], size=N_USERS, p=[0.48, 0.34, 0.18])
    plan_types = rng.choice(["Basic", "Pro", "Enterprise"], size=N_USERS, p=[0.52, 0.35, 0.13])
    monthly_fees = np.array([PLANS[p] for p in plan_types], dtype=float)
    channels = rng.choice(
        ["Organic", "Paid Ads", "Referral", "Partner"],
        size=N_USERS,
        p=[0.35, 0.38, 0.17, 0.10],
    )

    latent_risk = rng.normal(0.0, 1.0, size=N_USERS)
    latent_risk += np.where(plan_types == "Basic", 0.25, np.where(plan_types == "Enterprise", -0.35, 0.0))
    latent_risk += np.where(channels == "Paid Ads", 0.20, np.where(channels == "Referral", -0.25, 0.0))

    users_df = pd.DataFrame(
        {
            "user_id": user_ids,
            "signup_date": signup_dates,
            "city_tier": city_tiers,
            "plan_type": plan_types,
            "monthly_fee_inr": monthly_fees,
            "acquisition_channel": channels,
            "churned_30d": 0,
        }
    )
    return users_df, latent_risk


def generate_transactions(
    rng: np.random.Generator,
    users_df: pd.DataFrame,
    latent_risk: np.ndarray,
) -> pd.DataFrame:
    """Generate monthly subscription transactions with ~1.5% duplicates and minor amount anomalies."""
    rows = []
    txn_id = 1
    cutoff_30d = REFERENCE_DATE - timedelta(days=30)

    for idx, row in users_df.iterrows():
        uid = int(row["user_id"])
        s_date = row["signup_date"]
        fee = float(row["monthly_fee_inr"])
        risk = float(latent_risk[idx])

        preferred_method = rng.choice(["UPI", "Card", "NetBanking"], p=[0.58, 0.30, 0.12])
        cur_date = s_date
        is_active = True

        while cur_date <= REFERENCE_DATE and is_active:
            is_recent = cur_date >= cutoff_30d
            fail_prob = 0.04 + (0.14 if is_recent and risk > 0.5 else 0.02)
            fail_prob = float(np.clip(fail_prob + max(0.0, risk) * 0.04, 0.02, 0.45))

            r = rng.random()
            if r < fail_prob:
                status = "FAILED"
            elif r < fail_prob + 0.025:
                status = "REFUNDED"
            else:
                status = "SUCCESS"

            method = preferred_method if rng.random() < 0.85 else rng.choice(["UPI", "Card", "NetBanking"])
            rows.append((txn_id, uid, cur_date, fee, method, status))
            txn_id += 1

            # Natural retention decay: higher risk users stop renewing earlier
            stop_prob = 0.04 + max(0.0, risk) * 0.05
            if status == "FAILED":
                stop_prob += 0.12
            if cur_date < cutoff_30d and rng.random() < stop_prob:
                is_active = False

            cur_date = cur_date + timedelta(days=int(rng.integers(28, 33)))

    txns_df = pd.DataFrame(
        rows,
        columns=["txn_id", "user_id", "txn_date", "amount_inr", "payment_method", "status"],
    )

    # Inject ~1.5% duplicate transactions (same user_id, txn_date, amount_inr)
    n_dups = max(1, int(len(txns_df) * 0.015))
    dup_sample = txns_df.sample(n=n_dups, random_state=SEED).copy()
    dup_sample["txn_id"] = np.arange(txn_id, txn_id + n_dups)
    txn_id += n_dups

    # Inject a small number (~0.25%) of zero/negative amount anomalies for data quality audit
    n_bad_amt = max(5, int(len(txns_df) * 0.0025))
    bad_idx = rng.choice(txns_df.index.to_numpy(), size=n_bad_amt, replace=False)
    txns_df.loc[bad_idx, "amount_inr"] = rng.choice([0.0, -99.0, -499.0], size=n_bad_amt)

    txns_df = pd.concat([txns_df, dup_sample], ignore_index=True)
    return txns_df


def generate_support_tickets(
    rng: np.random.Generator,
    users_df: pd.DataFrame,
    latent_risk: np.ndarray,
) -> pd.DataFrame:
    """Generate support tickets with ~15% NULL csat_score values."""
    rows = []
    ticket_id = 1
    cutoff_90d = REFERENCE_DATE - timedelta(days=90)

    for idx, row in users_df.iterrows():
        uid = int(row["user_id"])
        s_date = row["signup_date"]
        risk = float(latent_risk[idx])

        expected_tickets = 0.6 + max(0.0, risk) * 0.8
        n_tickets = int(rng.poisson(expected_tickets))
        if n_tickets == 0:
            continue

        tenure_days = max(1, (REFERENCE_DATE - s_date).days)
        for _ in range(n_tickets):
            offset_days = int(rng.integers(0, tenure_days + 1))
            t_date = s_date + timedelta(days=offset_days)
            t_dt = datetime.combine(t_date, datetime.min.time()) + timedelta(
                hours=int(rng.integers(8, 22)),
                minutes=int(rng.integers(0, 60)),
            )

            if risk > 0.6 and t_date >= cutoff_90d:
                cat = rng.choice(
                    ["Billing", "Technical", "Onboarding", "Cancellation"],
                    p=[0.35, 0.25, 0.10, 0.30],
                )
            else:
                cat = rng.choice(
                    ["Billing", "Technical", "Onboarding", "Cancellation"],
                    p=[0.30, 0.40, 0.22, 0.08],
                )

            res_hours = float(
                np.round(
                    np.clip(
                        rng.gamma(shape=2.2, scale=8.0 + max(0.0, risk) * 14.0),
                        1.0,
                        168.0,
                    ),
                    1,
                )
            )

            if rng.random() < 0.15:
                csat = None
            else:
                base_csat = 4.2 - max(0.0, risk) * 1.1 - (res_hours / 80.0)
                csat = float(int(np.clip(np.round(rng.normal(base_csat, 0.8)), 1, 5)))

            rows.append((ticket_id, uid, t_dt, cat, res_hours, csat))
            ticket_id += 1

    return pd.DataFrame(
        rows,
        columns=["ticket_id", "user_id", "created_at", "category", "resolution_hours", "csat_score"],
    )


def generate_app_activity(
    rng: np.random.Generator,
    users_df: pd.DataFrame,
    latent_risk: np.ndarray,
) -> pd.DataFrame:
    """Generate periodic app activity events across user tenure."""
    rows = []
    event_id = 1
    cutoff_30d = REFERENCE_DATE - timedelta(days=30)

    for idx, row in users_df.iterrows():
        uid = int(row["user_id"])
        s_date = row["signup_date"]
        plan = row["plan_type"]
        risk = float(latent_risk[idx])

        base_sessions = {"Basic": 3.0, "Pro": 5.5, "Enterprise": 8.0}[plan]
        # Sample weekly activity snapshots across tenure
        cur_date = s_date
        while cur_date <= REFERENCE_DATE:
            is_recent = cur_date >= cutoff_30d
            # High-risk users experience a sharper drop in the last 30 days
            decay = (0.38 if risk > 0.4 else 0.95) if is_recent else 1.0
            lam = max(0.3, base_sessions * decay * np.exp(-0.25 * max(0.0, risk)))

            sessions = int(rng.poisson(lam))
            if sessions > 0:
                minutes = float(np.round(sessions * rng.uniform(6.0, 18.0), 1))
                core_used = int(rng.random() < (0.75 if plan != "Basic" else 0.50))
                rows.append((event_id, uid, cur_date, sessions, minutes, core_used))
                event_id += 1

            cur_date = cur_date + timedelta(days=7)

    return pd.DataFrame(
        rows,
        columns=[
            "event_id",
            "user_id",
            "event_date",
            "sessions_count",
            "minutes_spent",
            "core_feature_used",
        ],
    )


def assign_churn_labels(
    rng: np.random.Generator,
    users_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    tickets_df: pd.DataFrame,
    activity_df: pd.DataFrame,
) -> pd.DataFrame:
    """Assign probabilistic churned_30d labels (~18%-24%) from realized behavioral signals + noise."""
    cutoff_30d = REFERENCE_DATE - timedelta(days=30)
    cutoff_60d = REFERENCE_DATE - timedelta(days=60)

    # 1. Failed UPI/Card payments in last 30 days
    recent_failed = (
        txns_df[
            (txns_df["txn_date"] >= cutoff_30d)
            & (txns_df["status"] == "FAILED")
            & (txns_df["payment_method"].isin(["UPI", "Card"]))
        ]
        .groupby("user_id")
        .size()
        .reindex(users_df["user_id"], fill_value=0)
        .to_numpy()
    )

    # 2. Session drop: recent 30d vs prior 30d
    s_recent = (
        activity_df[activity_df["event_date"] >= cutoff_30d]
        .groupby("user_id")["sessions_count"]
        .sum()
        .reindex(users_df["user_id"], fill_value=0)
        .to_numpy()
    )
    s_prior = (
        activity_df[(activity_df["event_date"] >= cutoff_60d) & (activity_df["event_date"] < cutoff_30d)]
        .groupby("user_id")["sessions_count"]
        .sum()
        .reindex(users_df["user_id"], fill_value=0)
        .to_numpy()
    )
    session_drop = np.clip((s_prior - s_recent) / np.maximum(s_prior, 1.0), 0.0, 1.0)

    # 3. Slow ticket resolution & low CSAT
    avg_res = (
        tickets_df.groupby("user_id")["resolution_hours"]
        .mean()
        .reindex(users_df["user_id"], fill_value=12.0)
        .to_numpy()
    )
    avg_csat = (
        tickets_df.groupby("user_id")["csat_score"]
        .mean()
        .reindex(users_df["user_id"], fill_value=4.0)
        .fillna(4.0)
        .to_numpy()
    )

    noise = rng.normal(0.0, 0.85, size=len(users_df))
    raw_logit = (
        1.15 * (recent_failed > 0).astype(float)
        + 1.35 * session_drop
        + 0.025 * np.clip(avg_res - 18.0, 0.0, 80.0)
        + 0.45 * np.clip(3.5 - avg_csat, 0.0, 2.5)
        + noise
    )

    # Calibrate intercept via binary search to target ~21% overall churn rate
    low, high = -6.0, 2.0
    for _ in range(30):
        mid = 0.5 * (low + high)
        probs = 1.0 / (1.0 + np.exp(-(raw_logit + mid)))
        if probs.mean() < 0.21:
            low = mid
        else:
            high = mid

    final_probs = 1.0 / (1.0 + np.exp(-(raw_logit + 0.5 * (low + high))))
    users_df = users_df.copy()
    users_df["churned_30d"] = (rng.random(len(users_df)) < final_probs).astype(int)
    return users_df


def main() -> None:
    rng = np.random.default_rng(SEED)
    engine = get_engine()

    print("Creating relational schema...")
    create_schema(engine)

    print("Generating synthetic datasets...")
    users_df, latent_risk = generate_users(rng)
    txns_df = generate_transactions(rng, users_df, latent_risk)
    tickets_df = generate_support_tickets(rng, users_df, latent_risk)
    activity_df = generate_app_activity(rng, users_df, latent_risk)
    users_df = assign_churn_labels(rng, users_df, txns_df, tickets_df, activity_df)

    print("Writing tables to database...")
    users_df.to_sql("users", engine, if_exists="append", index=False, chunksize=1000)
    txns_df.to_sql("transactions", engine, if_exists="append", index=False, chunksize=2000)
    tickets_df.to_sql("support_tickets", engine, if_exists="append", index=False, chunksize=2000)
    activity_df.to_sql("app_activity", engine, if_exists="append", index=False, chunksize=2000)

    churn_rate = users_df["churned_30d"].mean() * 100.0
    print(
        f"Data generation complete:\n"
        f"  users:           {len(users_df):,} rows (churn rate: {churn_rate:.2f}%)\n"
        f"  transactions:    {len(txns_df):,} rows\n"
        f"  support_tickets: {len(tickets_df):,} rows\n"
        f"  app_activity:    {len(activity_df):,} rows"
    )


if __name__ == "__main__":
    main()
