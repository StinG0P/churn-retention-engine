from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import PROJECT_ROOT


@dataclass(frozen=True)
class SimulationConfig:
    offer_discount_pct: float = 0.20
    outreach_cost_inr: float = 50.0
    expected_save_rate: float = 0.30
    retention_horizon_months: int = 6


def _evaluate_mask(
    name: str,
    targeted: np.ndarray,
    y_true: np.ndarray,
    monthly_fee_inr: np.ndarray,
    cfg: SimulationConfig,
) -> dict[str, Any]:
    targeted_count = int(targeted.sum())
    true_churners_targeted = int((targeted & (y_true == 1)).sum())
    expected_saves = true_churners_targeted * cfg.expected_save_rate

    retained_rev = float(
        (monthly_fee_inr[targeted & (y_true == 1)] * cfg.retention_horizon_months * cfg.expected_save_rate).sum()
    )
    campaign_cost = float((monthly_fee_inr[targeted] * cfg.offer_discount_pct + cfg.outreach_cost_inr).sum())
    net_profit = retained_rev - campaign_cost
    roi_pct = (net_profit / campaign_cost * 100.0) if campaign_cost > 0 else 0.0

    return {
        "strategy": name,
        "targeted_users": targeted_count,
        "true_churners_targeted": true_churners_targeted,
        "expected_saves": round(expected_saves, 1),
        "retained_revenue_inr": round(retained_rev, 2),
        "campaign_cost_inr": round(campaign_cost, 2),
        "net_profit_inr": round(net_profit, 2),
        "roi_pct": round(roi_pct, 2),
    }


def compute_expected_net_value(
    churn_prob: np.ndarray,
    monthly_fee_inr: np.ndarray,
    cfg: SimulationConfig | None = None,
) -> np.ndarray:
    c = cfg or SimulationConfig()
    expected_benefit = churn_prob * c.expected_save_rate * (c.retention_horizon_months * monthly_fee_inr)
    intervention_cost = c.offer_discount_pct * monthly_fee_inr + c.outreach_cost_inr
    return np.round(expected_benefit - intervention_cost, 2)


def run_retention_simulation(
    y_test: np.ndarray,
    y_prob_test: np.ndarray,
    monthly_fee_test: np.ndarray,
    cfg: SimulationConfig | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    c = cfg or SimulationConfig()
    out_dir = reports_dir or (PROJECT_ROOT / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    curve_rows = []
    for thr in thresholds:
        res = _evaluate_mask(f"Threshold {thr:.2f}", y_prob_test >= thr, y_test, monthly_fee_test, c)
        res["threshold"] = float(thr)
        curve_rows.append(res)

    best_point = max(curve_rows, key=lambda r: r["net_profit_inr"])
    opt_thr = best_point["threshold"]

    k15 = max(1, int(np.ceil(0.15 * len(y_test))))
    top15_mask = np.zeros(len(y_test), dtype=bool)
    top15_mask[np.argsort(y_prob_test)[::-1][:k15]] = True

    strategies = [
        _evaluate_mask("1. Do Nothing", np.zeros(len(y_test), dtype=bool), y_test, monthly_fee_test, c),
        _evaluate_mask("2. Blanket Offer (All Users)", np.ones(len(y_test), dtype=bool), y_test, monthly_fee_test, c),
        _evaluate_mask("3. Target Top 15% Risk", top15_mask, y_test, monthly_fee_test, c),
        _evaluate_mask(
            f"4. Profit-Optimal (p >= {opt_thr:.2f})",
            y_prob_test >= opt_thr,
            y_test,
            monthly_fee_test,
            c,
        ),
    ]

    plt.figure(figsize=(9, 5))
    plt.plot([r["threshold"] for r in curve_rows], [r["net_profit_inr"] for r in curve_rows], linewidth=2, color="#121417")
    plt.axvline(opt_thr, color="#D94E2A", linestyle="--", label=f"Optimal = {opt_thr:.2f} (₹{best_point['net_profit_inr']:,.0f})")
    plt.axhline(0, color="#9CA3AF", linestyle=":", linewidth=1)
    plt.title("Test-Set Net Retention Profit vs. Churn Probability Threshold")
    plt.xlabel("Churn Probability Threshold")
    plt.ylabel("Net Profit Saved (INR)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "profit_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    payload = {
        "assumptions": asdict(c),
        "test_set_size": int(len(y_test)),
        "test_churn_rate_pct": round(float(y_test.mean() * 100.0), 2),
        "optimal_threshold": opt_thr,
        "strategies": strategies,
    }
    (out_dir / "roi_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
