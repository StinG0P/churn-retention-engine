from pathlib import Path
from typing import Any
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import PROJECT_ROOT


def _format_reason(feature_name: str, raw_row: pd.Series) -> str:
    if feature_name.startswith("plan_type_"):
        return f"Plan tier: {feature_name.removeprefix('plan_type_')}"
    if feature_name.startswith("city_tier_"):
        return f"City tier: {feature_name.removeprefix('city_tier_')}"
    if feature_name.startswith("acquisition_channel_"):
        return f"Acquired via {feature_name.removeprefix('acquisition_channel_')}"

    val = raw_row.get(feature_name, 0.0)

    if feature_name == "failed_upi_card_30d":
        return f"{int(val)} failed UPI/Card payment(s) in last 30d"
    if feature_name == "failed_payments_30d":
        return f"{int(val)} failed payment(s) in last 30d"
    if feature_name == "session_change_ratio":
        pct = float(val) * 100.0
        return f"Sessions dropped {abs(pct):.0f}% vs prior 30d" if pct < 0 else f"Sessions up {pct:.0f}% vs prior 30d"
    if feature_name == "avg_resolution_hours":
        return f"Slow ticket resolution ({float(val):.1f}h avg)"
    if feature_name == "max_resolution_hours":
        return f"Peak ticket resolution delay ({float(val):.1f}h)"
    if feature_name == "avg_csat_score":
        return f"CSAT score {float(val):.1f}/5.0"
    if feature_name == "cancellation_tickets":
        return f"{int(val)} cancellation ticket(s)"
    if feature_name == "billing_tickets":
        return f"{int(val)} billing ticket(s)"
    if feature_name == "days_since_last_txn":
        return f"{int(val)} days since last payment"
    if feature_name == "payment_failure_rate":
        return f"Payment failure rate {float(val) * 100:.0f}%"
    if feature_name == "core_feature_adoption_rate":
        return f"Core feature adoption {float(val) * 100:.0f}%"
    if feature_name == "sessions_last_30d":
        return f"{int(val)} sessions in last 30d"
    if feature_name == "sessions_prev_30d":
        return f"{int(val)} sessions in prior 30d"
    if feature_name == "minutes_last_30d":
        return f"{float(val):.0f} mins in app (last 30d)"
    if feature_name == "tenure_days":
        return f"Account tenure {int(val)} days"
    if feature_name == "monthly_fee_inr":
        return f"Monthly fee ₹{float(val):,.0f}"

    return f"{feature_name.replace('_', ' ')}: {val}"


def _extract_positive_class_shap(shap_vals: Any) -> np.ndarray:
    # TreeExplainer returns a 2-element list or 3D array for binary classifiers
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1], dtype=float)
    arr = np.asarray(shap_vals, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def generate_shap_explanations(
    model: Any,
    X_proc_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    reports_dir: Path | None = None,
    top_n_global: int = 8,
) -> dict[str, Any]:
    out_dir = reports_dir or (PROJECT_ROOT / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    if hasattr(model, "coef_"):
        explainer = shap.LinearExplainer(model, X_proc_df)
        raw_shap = explainer.shap_values(X_proc_df)
    else:
        explainer = shap.TreeExplainer(model)
        raw_shap = explainer.shap_values(X_proc_df)

    shap_matrix = _extract_positive_class_shap(raw_shap)
    feature_names = list(X_proc_df.columns)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_matrix, X_proc_df, show=False, max_display=12)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_matrix, X_proc_df, plot_type="bar", show=False, max_display=12)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(shap_matrix).mean(axis=0)
    ranked_idx = np.argsort(mean_abs)[::-1][:top_n_global]
    top_global_features = [
        {"feature": feature_names[i], "mean_abs_shap": round(float(mean_abs[i]), 4)}
        for i in ranked_idx
    ]

    top_3_reasons: list[str] = []
    for row_idx in range(len(X_proc_df)):
        row_shap = shap_matrix[row_idx]
        pos_indices = np.where(row_shap > 0)[0]
        if len(pos_indices) >= 3:
            chosen = pos_indices[np.argsort(row_shap[pos_indices])[::-1][:3]]
        else:
            chosen = np.argsort(np.abs(row_shap))[::-1][:3]

        raw_row = raw_df.iloc[row_idx]
        reasons = [_format_reason(feature_names[c], raw_row) for c in chosen]
        top_3_reasons.append(" | ".join(reasons))

    return {
        "top_global_features": top_global_features,
        "top_3_reasons": top_3_reasons,
    }
