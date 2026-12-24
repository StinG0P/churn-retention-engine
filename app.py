import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import PROJECT_ROOT
from src.database import get_engine, run_sql_file

CANVAS_BG = "#F5F6F4"
CARD_BG = "#FFFFFF"
BORDER_COLOR = "#E2E4E0"
INK = "#121417"
MUTED_INK = "#525866"
ACCENT = "#D94E2A"
GRID_COLOR = "#E5E7EB"

st.set_page_config(
    page_title="Customer Churn & Revenue Retention Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        #MainMenu, footer, [data-testid="stDecoration"] {{
            display: none;
        }}
        html, body, [class*="css"], .stApp {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: {CANVAS_BG};
            color: {INK};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {CARD_BG};
            border-right: 1px solid {BORDER_COLOR};
        }}
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 3rem;
        }}
        h1, h2, h3 {{
            color: {INK};
            letter-spacing: -0.02em;
            font-weight: 700;
        }}
        .page-sub {{
            color: {MUTED_INK};
            font-size: 0.92rem;
            margin-top: -0.4rem;
            margin-bottom: 1.5rem;
        }}
        .kpi-card {{
            background-color: {CARD_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            padding: 18px 20px;
            margin-bottom: 14px;
        }}
        .kpi-label {{
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {MUTED_INK};
            margin-bottom: 8px;
        }}
        .kpi-value {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.7rem;
            font-weight: 700;
            color: {INK};
            line-height: 1.15;
        }}
        .kpi-value.accent {{
            color: {ACCENT};
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {MUTED_INK};
            margin-top: 6px;
        }}
        .sim-strip {{
            background-color: {CARD_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            padding: 16px 20px;
            margin: 10px 0 18px 0;
        }}
        .sim-label {{
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {MUTED_INK};
            margin-bottom: 4px;
        }}
        .sim-num {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.25rem;
            font-weight: 600;
            color: {INK};
        }}
        .sim-num.accent {{
            color: {ACCENT};
        }}
        .note-box {{
            background-color: {CARD_BG};
            border: 1px solid {BORDER_COLOR};
            border-left: 3px solid {ACCENT};
            border-radius: 10px;
            padding: 14px 18px;
            font-size: 0.88rem;
            color: {INK};
            margin: 14px 0 22px 0;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 24px;
            border-bottom: 1px solid {BORDER_COLOR};
            margin-bottom: 1.25rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            font-size: 0.9rem;
            font-weight: 600;
            color: {MUTED_INK};
            padding: 10px 2px;
        }}
        .stTabs [aria-selected="true"] {{
            color: {INK} !important;
            border-bottom: 2px solid {ACCENT} !important;
        }}
        .stDownloadButton button {{
            background-color: {ACCENT};
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
            font-weight: 600;
            padding: 0.5rem 1.1rem;
        }}
        .stDownloadButton button:hover {{
            background-color: #B83D1E;
            color: #FFFFFF;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=300)
def load_scored_users() -> pd.DataFrame:
    return pd.read_parquet(PROJECT_ROOT / "data" / "scored_users.parquet")


@st.cache_data(ttl=300)
def load_json_report(filename: str) -> dict:
    return json.loads((PROJECT_ROOT / "reports" / filename).read_text(encoding="utf-8"))


@st.cache_data(ttl=300)
def load_sql_table(sql_filename: str) -> pd.DataFrame:
    engine = get_engine()
    return run_sql_file(engine, PROJECT_ROOT / "sql" / sql_filename)


def render_kpi_card(label: str, value: str, subtext: str, accent: bool = False) -> None:
    val_cls = "kpi-value accent" if accent else "kpi-value"
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="{val_cls}">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def compute_simulation(
    df: pd.DataFrame,
    threshold: float,
    discount_pct: float,
    outreach_cost: float,
    save_rate: float,
    horizon_months: int,
) -> dict[str, float]:
    targeted = df["churn_prob"].to_numpy() >= threshold
    y_true = df["churned_30d"].to_numpy()
    fees = df["monthly_fee_inr"].to_numpy(dtype=float)

    retained_rev = float((fees[targeted & (y_true == 1)] * horizon_months * save_rate).sum())
    campaign_cost = float((fees[targeted] * discount_pct + outreach_cost).sum())
    net_profit = retained_rev - campaign_cost
    roi_pct = (net_profit / campaign_cost * 100.0) if campaign_cost > 0 else 0.0

    return {
        "threshold": threshold,
        "targeted_users": int(targeted.sum()),
        "retained_revenue_inr": retained_rev,
        "campaign_cost_inr": campaign_cost,
        "net_profit_inr": net_profit,
        "roi_pct": roi_pct,
    }


def _apply_chart_theme(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color=INK, size=12),
        height=height,
        margin=dict(l=36, r=20, t=42, b=36),
        hoverlabel=dict(bgcolor=CARD_BG, bordercolor=BORDER_COLOR, font=dict(color=INK)),
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER_COLOR, tickfont=dict(color=MUTED_INK))
    fig.update_yaxes(showgrid=True, gridcolor=GRID_COLOR, zeroline=False, tickfont=dict(color=MUTED_INK))
    return fig


def main() -> None:
    scored_df = load_scored_users()
    model_metrics = load_json_report("model_metrics.json")
    roi_data = load_json_report("roi_comparison.json")
    audit_df = load_sql_table("01_data_quality_audit.sql")
    cohort_df = load_sql_table("02_cohort_retention.sql")
    rfm_df = load_sql_table("03_rfm_segmentation.sql")

    best_model_name = model_metrics["best_model"]
    best_test_pr_auc = model_metrics["models"][best_model_name]["test"]["pr_auc"]
    max_test_profit = max(s["net_profit_inr"] for s in roi_data["strategies"])
    overall_churn_pct = scored_df["churned_30d"].mean() * 100.0

    st.title("Customer Churn & Revenue Retention Engine")
    st.markdown(
        '<div class="page-sub">Subscription Retention Analytics & INR Campaign Simulator</div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("Simulation Parameters")
        st.caption("Adjust retention offer economics and probability cutoff.")
        discount_pct = st.slider("Offer Discount (%)", 5, 40, 20, 5) / 100.0
        outreach_cost = float(st.slider("Outreach Cost (INR / user)", 0, 200, 50, 10))
        save_rate = st.slider("Expected Save Rate (%)", 10, 60, 30, 5) / 100.0
        horizon_months = st.slider("Retention Horizon (Months)", 1, 12, 6, 1)
        prob_threshold = st.slider(
            "Churn Probability Threshold",
            0.05,
            0.95,
            float(roi_data["optimal_threshold"]),
            0.01,
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Executive Simulator", "Cohorts & RFM", "At-Risk Queue", "Model Benchmark"]
    )

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Total Subscribers", f"{len(scored_df):,}", "12-month relational history")
        with c2:
            render_kpi_card("30-Day Churn Rate", f"{overall_churn_pct:.2f}%", "Observed cohort baseline")
        with c3:
            render_kpi_card("Test PR-AUC", f"{best_test_pr_auc:.4f}", f"Selected: {best_model_name}")
        with c4:
            render_kpi_card(
                "Max Test Net Profit",
                f"₹{max_test_profit:,.0f}",
                f"Held-out test set (n={roi_data['test_set_size']})",
                accent=True,
            )

        sim_now = compute_simulation(
            scored_df, prob_threshold, discount_pct, outreach_cost, save_rate, horizon_months
        )
        st.markdown(
            f"""
            <div class="sim-strip">
                <div style="display:grid; grid-template-columns: repeat(5, 1fr); gap: 16px;">
                    <div><div class="sim-label">Targeted Users</div><div class="sim-num">{sim_now['targeted_users']:,}</div></div>
                    <div><div class="sim-label">Campaign Cost</div><div class="sim-num">₹{sim_now['campaign_cost_inr']:,.0f}</div></div>
                    <div><div class="sim-label">Retained Revenue</div><div class="sim-num">₹{sim_now['retained_revenue_inr']:,.0f}</div></div>
                    <div><div class="sim-label">Net Profit Saved</div><div class="sim-num accent">₹{sim_now['net_profit_inr']:,.0f}</div></div>
                    <div><div class="sim-label">Campaign ROI</div><div class="sim-num">{sim_now['roi_pct']:.1f}%</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
        curve_df = pd.DataFrame(
            [
                compute_simulation(scored_df, float(t), discount_pct, outreach_cost, save_rate, horizon_months)
                for t in thresholds
            ]
        )
        best_row = curve_df.loc[curve_df["net_profit_inr"].idxmax()]

        fig_profit = go.Figure()
        fig_profit.add_trace(
            go.Scatter(
                x=curve_df["threshold"],
                y=curve_df["net_profit_inr"],
                mode="lines",
                name="Net Profit (INR)",
                line=dict(color=INK, width=2.5),
                hovertemplate="Threshold: %{x:.2f}<br>Net Profit: ₹%{y:,.0f}<extra></extra>",
            )
        )
        fig_profit.add_vline(
            x=prob_threshold,
            line_dash="dash",
            line_color=ACCENT,
            line_width=1.5,
            annotation_text=f"Selected: {prob_threshold:.2f}",
            annotation_font_color=ACCENT,
        )
        fig_profit.add_trace(
            go.Scatter(
                x=[best_row["threshold"]],
                y=[best_row["net_profit_inr"]],
                mode="markers",
                name=f"Optimal ({best_row['threshold']:.2f})",
                marker=dict(color=ACCENT, size=10),
                hovertemplate="Optimal Threshold: %{x:.2f}<br>Peak Profit: ₹%{y:,.0f}<extra></extra>",
            )
        )
        fig_profit.update_layout(
            title="Net Retention Profit (INR) vs. Churn Probability Threshold",
            xaxis_title="Churn Probability Threshold",
            yaxis_title="Net Profit Saved (INR)",
            showlegend=False,
        )
        st.plotly_chart(_apply_chart_theme(fig_profit, height=390), width="stretch")

        st.subheader("Held-Out Test Set Strategy Benchmark")
        st.dataframe(pd.DataFrame(roi_data["strategies"]), width="stretch", hide_index=True)

    with tab2:
        st.subheader("Monthly Signup Cohort Retention Matrix (%)")
        offset_cols = [c for c in cohort_df.columns if c.endswith("_pct")]
        fig_cohort = px.imshow(
            cohort_df[offset_cols].to_numpy(dtype=float),
            x=[c.replace("_pct", "").upper() for c in offset_cols],
            y=cohort_df["cohort_month"].tolist(),
            text_auto=".1f",
            aspect="auto",
            color_continuous_scale=[[0.0, CANVAS_BG], [0.5, "#7C828D"], [1.0, INK]],
            labels=dict(x="Months Since Signup", y="Signup Cohort", color="Retention %"),
        )
        fig_cohort = _apply_chart_theme(fig_cohort, height=430)
        fig_cohort.update_yaxes(showgrid=False)
        st.plotly_chart(fig_cohort, width="stretch")

        col_rfm, col_audit = st.columns([1.25, 1.0])
        with col_rfm:
            st.subheader("RFM Segment Breakdown")
            rfm_sorted = rfm_df.sort_values("churn_rate_pct", ascending=True)
            bar_colors = [ACCENT if r == "Hibernating" else INK for r in rfm_sorted["segment"]]
            fig_rfm = go.Figure(
                go.Bar(
                    x=rfm_sorted["churn_rate_pct"],
                    y=rfm_sorted["segment"],
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{v:.1f}%" for v in rfm_sorted["churn_rate_pct"]],
                    textposition="outside",
                    hovertemplate="%{y}<br>Churn Rate: %{x:.2f}%<extra></extra>",
                )
            )
            fig_rfm.update_layout(
                title="30-Day Churn Rate (%) by RFM Segment",
                xaxis_title="Churn Rate (%)",
                yaxis_title="",
            )
            fig_rfm = _apply_chart_theme(fig_rfm, height=320)
            fig_rfm.update_xaxes(range=[0, max(rfm_sorted["churn_rate_pct"]) * 1.18], showgrid=True, gridcolor=GRID_COLOR)
            fig_rfm.update_yaxes(showgrid=False)
            st.plotly_chart(fig_rfm, width="stretch")
            st.dataframe(rfm_df, width="stretch", hide_index=True)

        with col_audit:
            st.subheader("Data Quality Audit")
            st.dataframe(audit_df, width="stretch", hide_index=True)

    with tab3:
        st.subheader("At-Risk Customer Triage Queue")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            sel_plans = st.multiselect(
                "Plan Type",
                options=sorted(scored_df["plan_type"].unique()),
                default=sorted(scored_df["plan_type"].unique()),
            )
        with f2:
            sel_cities = st.multiselect(
                "City Tier",
                options=sorted(scored_df["city_tier"].unique()),
                default=sorted(scored_df["city_tier"].unique()),
            )
        with f3:
            sel_tiers = st.multiselect(
                "Risk Tier",
                options=["High", "Medium", "Low"],
                default=["High", "Medium"],
            )
        with f4:
            min_prob = st.slider("Min Churn Probability", 0.0, 0.95, 0.46, 0.01)

        filtered = scored_df[
            scored_df["plan_type"].isin(sel_plans)
            & scored_df["city_tier"].isin(sel_cities)
            & scored_df["risk_tier"].isin(sel_tiers)
            & (scored_df["churn_prob"] >= min_prob)
        ].sort_values("expected_net_value_inr", ascending=False)

        display_cols = [
            "user_id",
            "plan_type",
            "city_tier",
            "monthly_fee_inr",
            "churn_prob",
            "risk_tier",
            "expected_net_value_inr",
            "top_3_reasons",
        ]
        st.caption(f"Showing {len(filtered):,} prioritized accounts sorted by Expected Net Value (INR).")
        st.dataframe(filtered[display_cols], width="stretch", hide_index=True, height=440)

        st.download_button(
            label="Download Action List (CSV)",
            data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
            file_name="retention_action_queue.csv",
            mime="text/csv",
        )

    with tab4:
        st.subheader("Model Benchmark (Stratified 70/15/15 Split)")
        bench_rows = []
        for name, m in model_metrics["models"].items():
            t = m["test"]
            bench_rows.append(
                {
                    "Model": name + (" (Selected)" if name == best_model_name else ""),
                    "CV PR-AUC": m["cv_pr_auc_mean"],
                    "Val PR-AUC": m["val"]["pr_auc"],
                    "Test ROC-AUC": t["roc_auc"],
                    "Test PR-AUC": t["pr_auc"],
                    "Test F1": t["f1"],
                    "Precision@Top15%": t["precision_at_top15"],
                    "Recall@Top15%": t["recall_at_top15"],
                    "Brier Score": t["brier_score"],
                }
            )
        st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

        st.markdown(
            """
            <div class="note-box">
                <strong>Model Selection Note:</strong> Logistic Regression achieved the highest validation PR-AUC (0.5241)
                and test PR-AUC (0.5014) because the underlying risk signals are primarily additive in log-odds.
                Since <code>class_weight="balanced"</code> shifts predicted probabilities upward, applying post-hoc
                calibration (Platt scaling or isotonic regression) is recommended before using raw probabilities in
                automated billing workflows.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Global SHAP Feature Importance")
        shap_df = pd.DataFrame(model_metrics["top_global_shap_features"]).sort_values(
            "mean_abs_shap", ascending=True
        )
        n_feats = len(shap_df)
        colors = [ACCENT if idx >= n_feats - 2 else INK for idx in range(n_feats)]

        fig_shap = go.Figure(
            go.Bar(
                x=shap_df["mean_abs_shap"],
                y=shap_df["feature"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:.4f}" for v in shap_df["mean_abs_shap"]],
                textposition="outside",
                hovertemplate="%{y}<br>Mean |SHAP|: %{x:.4f}<extra></extra>",
            )
        )
        fig_shap.update_layout(
            title="Top 8 Global Churn Drivers (Mean |SHAP|)",
            xaxis_title="Mean |SHAP| Impact on Log-Odds",
            yaxis_title="",
        )
        fig_shap = _apply_chart_theme(fig_shap, height=380)
        fig_shap.update_xaxes(range=[0, max(shap_df["mean_abs_shap"]) * 1.18], showgrid=True, gridcolor=GRID_COLOR)
        fig_shap.update_yaxes(showgrid=False)
        st.plotly_chart(fig_shap, width="stretch")


if __name__ == "__main__":
    main()
