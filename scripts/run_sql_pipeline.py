import pandas as pd
from sqlalchemy import text

from src.config import PROJECT_ROOT
from src.database import get_engine, run_sql_file

SQL_DIR = PROJECT_ROOT / "sql"
DATA_DIR = PROJECT_ROOT / "data"


def print_section(title: str) -> None:
    bar = "=" * 72
    print(f"\n{bar}\n{title}\n{bar}")


def main() -> None:
    engine = get_engine()
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)

    print_section("0. TABLE ROW COUNTS")
    with engine.connect() as conn:
        for table in ("users", "transactions", "support_tickets", "app_activity"):
            count = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one()
            print(f"  {table:<18} {count:>10,} rows")

    print_section("1. DATA QUALITY AUDIT (01_data_quality_audit.sql)")
    audit_df = run_sql_file(engine, SQL_DIR / "01_data_quality_audit.sql")
    print(audit_df.to_string(index=False))

    print_section("2. MONTHLY COHORT RETENTION MATRIX (02_cohort_retention.sql)")
    cohort_df = run_sql_file(engine, SQL_DIR / "02_cohort_retention.sql")
    print(cohort_df.to_string(index=False, na_rep="-"))

    print_section("3. RFM SEGMENTATION BREAKDOWN (03_rfm_segmentation.sql)")
    rfm_df = run_sql_file(engine, SQL_DIR / "03_rfm_segmentation.sql")
    print(rfm_df.to_string(index=False))

    print_section("4. CHURN FEATURE STORE EXPORT (04_churn_feature_store.sql)")
    features_df = run_sql_file(engine, SQL_DIR / "04_churn_feature_store.sql")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_DIR / "features.parquet"
    features_df.to_parquet(output_path, index=False, engine="pyarrow")

    churn_rate = features_df["churned_30d"].mean() * 100.0
    total_nulls = int(features_df.isna().sum().sum())
    print(f"  Exported to:   {output_path}")
    print(f"  Shape:         {features_df.shape[0]:,} rows x {features_df.shape[1]} columns")
    print(f"  Total NULLs:   {total_nulls}")
    print(f"  Churn rate:    {churn_rate:.2f}%")
    print("\n  Sample (first 5 rows, first 10 columns):")
    print(features_df.iloc[:5, :10].to_string(index=False))


if __name__ == "__main__":
    main()
