import py_compile
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT
from src.database import get_engine, run_sql_file


def check_artifacts() -> None:
    required_files = [
        "data/retention.db",
        "data/features.parquet",
        "data/scored_users.parquet",
        "models/best_model.joblib",
        "models/preprocessor.joblib",
        "reports/model_metrics.json",
        "reports/roi_comparison.json",
        "reports/profit_curve.png",
        "reports/shap_bar.png",
        "reports/shap_summary.png",
        "app.py",
        "README.md",
    ]
    missing = [f for f in required_files if not (PROJECT_ROOT / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required artifacts: {missing}")
    print(f"[PASS] All {len(required_files)} required artifacts exist.")


def check_sql_queries() -> None:
    engine = get_engine()
    for sql_file in (
        "01_data_quality_audit.sql",
        "02_cohort_retention.sql",
        "03_rfm_segmentation.sql",
        "04_churn_feature_store.sql",
    ):
        df = run_sql_file(engine, PROJECT_ROOT / "sql" / sql_file)
        if df.empty:
            raise ValueError(f"SQL file returned empty result: {sql_file}")
    print("[PASS] All 4 SQL scripts executed cleanly.")


def check_streamlit_app() -> None:
    app_path = PROJECT_ROOT / "app.py"
    py_compile.compile(str(app_path), doraise=True)
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    if at.exception:
        raise RuntimeError(f"Streamlit AppTest raised exception: {at.exception}")
    print("[PASS] app.py compiled and passed headless Streamlit AppTest with 0 exceptions.")


def main() -> None:
    check_artifacts()
    check_sql_queries()
    check_streamlit_app()
    print("\nAll Phase 3 smoke checks passed.")


if __name__ == "__main__":
    main()
