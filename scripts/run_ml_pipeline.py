import json
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.ml.explain import generate_shap_explanations
from src.ml.features import (
    load_feature_dataset,
    run_leakage_and_sanity_checks,
    split_feature_columns,
)
from src.ml.simulator import (
    SimulationConfig,
    compute_expected_net_value,
    run_retention_simulation,
)
from src.ml.train import make_stratified_splits, train_and_evaluate_models


def _assign_risk_tier(prob: float) -> str:
    if prob >= 0.65:
        return "High"
    if prob >= 0.35:
        return "Medium"
    return "Low"


def print_section(title: str) -> None:
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")


def main() -> None:
    reports_dir = PROJECT_ROOT / "reports"
    data_dir = PROJECT_ROOT / "data"
    reports_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    df = load_feature_dataset()
    dropped_cols, used_cols, cat_cols, num_cols = split_feature_columns(df)
    sanity = run_leakage_and_sanity_checks(df, used_cols, cat_cols, num_cols)

    print_section("1. LEAKAGE & SANITY CHECKS")
    print(f"  Status:          {sanity['status']}")
    print(f"  Dropped cols:    {dropped_cols}")
    print(f"  Used cols ({len(used_cols)}):  {used_cols}")
    print(f"  Max |corr|:      {sanity['max_abs_target_corr']} ({sanity['max_corr_feature']})")
    print(f"  Nulls / Infs:    {sanity['null_count']} / {sanity['inf_count']}")

    splits = make_stratified_splits(df, used_cols)
    train_out = train_and_evaluate_models(splits, cat_cols, num_cols)

    print_section("2. MODEL COMPARISON ON HELD-OUT TEST SET (70/15/15 SPLIT)")
    rows = []
    for name, m in train_out["metrics"].items():
        t = m["test"]
        rows.append(
            {
                "model": name + (" *" if name == train_out["best_model_name"] else ""),
                "cv_pr_auc": m["cv_pr_auc_mean"],
                "val_pr_auc": m["val"]["pr_auc"],
                "test_roc_auc": t["roc_auc"],
                "test_pr_auc": t["pr_auc"],
                "test_f1": t["f1"],
                "p_at_top15": t["precision_at_top15"],
                "r_at_top15": t["recall_at_top15"],
                "brier_score": t["brier_score"],
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n  * Best model selected by Val PR-AUC: {train_out['best_model_name']}")

    # Score all 5,000 users and generate SHAP explanations
    preprocessor = train_out["preprocessor"]
    best_model = train_out["best_model"]
    X_all_proc = pd.DataFrame(
        preprocessor.transform(df[used_cols]),
        columns=train_out["feature_names"],
    )
    all_probs = best_model.predict_proba(X_all_proc)[:, 1]

    shap_out = generate_shap_explanations(best_model, X_all_proc, df, reports_dir=reports_dir)

    print_section("3. TOP 8 GLOBAL SHAP FEATURES")
    print(pd.DataFrame(shap_out["top_global_features"]).to_string(index=False))

    sim_cfg = SimulationConfig()
    sim_out = run_retention_simulation(
        y_test=splits.y_test,
        y_prob_test=train_out["test_prob"],
        monthly_fee_test=splits.test_meta["monthly_fee_inr"].to_numpy(dtype=float),
        cfg=sim_cfg,
        reports_dir=reports_dir,
    )

    print_section("4. TEST-SET INR ROI COMPARISON (4 RETENTION STRATEGIES)")
    print(pd.DataFrame(sim_out["strategies"]).to_string(index=False))

    # Export scored_users.parquet & model_metrics.json
    scored_df = df[["user_id", "city_tier", "plan_type", "monthly_fee_inr", "churned_30d"]].copy()
    scored_df["churn_prob"] = np.round(all_probs, 4)
    scored_df["risk_tier"] = [_assign_risk_tier(p) for p in all_probs]
    scored_df["expected_net_value_inr"] = compute_expected_net_value(
        all_probs, df["monthly_fee_inr"].to_numpy(dtype=float), sim_cfg
    )
    scored_df["top_3_reasons"] = shap_out["top_3_reasons"]
    scored_path = data_dir / "scored_users.parquet"
    scored_df.to_parquet(scored_path, index=False, engine="pyarrow")

    metrics_payload = {
        "leakage_check": sanity,
        "best_model": train_out["best_model_name"],
        "models": train_out["metrics"],
        "top_global_shap_features": shap_out["top_global_features"],
    }
    (reports_dir / "model_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print_section("5. SAMPLE HIGH-RISK SCORED USERS (TOP 3 BY CHURN PROB)")
    high_risk = scored_df[scored_df["risk_tier"] == "High"].sort_values("churn_prob", ascending=False).head(3)
    for _, r in high_risk.iterrows():
        print(
            f"  user_id={int(r['user_id'])} | {r['plan_type']} (₹{r['monthly_fee_inr']:,.0f}) | "
            f"prob={r['churn_prob']:.3f} | exp_net_val=₹{r['expected_net_value_inr']:,.2f}\n"
            f"    Drivers: {r['top_3_reasons']}"
        )

    print(f"\nSaved scored users to {scored_path} ({len(scored_df):,} rows)")
    print(f"Saved reports to {reports_dir}")


if __name__ == "__main__":
    main()
