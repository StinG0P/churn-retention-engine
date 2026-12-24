from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import PROJECT_ROOT

TARGET_COL = "churned_30d"

# Exclude identifiers, target, and post-scoring columns to prevent train/serve leakage
LEAKAGE_DROP_COLS: tuple[str, ...] = (
    "user_id",
    "signup_date",
    "churned_30d",
    "churn_prob",
    "risk_tier",
    "expected_net_value_inr",
    "top_3_reasons",
)

CATEGORICAL_COLS: tuple[str, ...] = (
    "city_tier",
    "plan_type",
    "acquisition_channel",
)


def load_feature_dataset(path: Path | None = None) -> pd.DataFrame:
    dataset_path = path or (PROJECT_ROOT / "data" / "features.parquet")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {dataset_path}")
    return pd.read_parquet(dataset_path)


def split_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str], list[str]]:
    dropped_cols = [c for c in LEAKAGE_DROP_COLS if c in df.columns]
    used_cols = [c for c in df.columns if c not in LEAKAGE_DROP_COLS]
    cat_cols = [c for c in CATEGORICAL_COLS if c in used_cols]
    num_cols = [c for c in used_cols if c not in cat_cols]
    return dropped_cols, used_cols, cat_cols, num_cols


def run_leakage_and_sanity_checks(
    df: pd.DataFrame,
    used_cols: list[str],
    cat_cols: list[str],
    num_cols: list[str],
    target_col: str = TARGET_COL,
) -> dict[str, Any]:
    leaked = [c for c in used_cols if c in LEAKAGE_DROP_COLS]
    if leaked:
        raise ValueError(f"Leakage guard violated; forbidden columns present: {leaked}")

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' missing from dataset")

    X = df[used_cols]
    y = df[target_col].astype(float)

    null_count = int(X.isna().sum().sum())
    inf_count = int(np.isinf(df[num_cols].to_numpy(dtype=float)).sum()) if num_cols else 0
    constant_cols = [c for c in used_cols if X[c].nunique(dropna=False) <= 1]

    corrs: dict[str, float] = {}
    for col in num_cols:
        col_vals = df[col].astype(float)
        if col_vals.std() > 0 and y.std() > 0:
            corrs[col] = abs(float(col_vals.corr(y)))

    max_corr_feature = max(corrs, key=corrs.get) if corrs else ""
    max_abs_target_corr = corrs.get(max_corr_feature, 0.0)

    # Guard against near-deterministic proxy features leaking the target
    if max_abs_target_corr > 0.90:
        raise ValueError(
            f"Potential target leakage detected: '{max_corr_feature}' "
            f"has |corr|={max_abs_target_corr:.4f} > 0.90 with {target_col}"
        )

    status = "PASS" if (null_count == 0 and inf_count == 0 and not constant_cols) else "WARN"
    return {
        "status": status,
        "dropped_cols": [c for c in LEAKAGE_DROP_COLS if c in df.columns],
        "used_cols": used_cols,
        "categorical_cols": cat_cols,
        "numeric_cols": num_cols,
        "null_count": null_count,
        "inf_count": inf_count,
        "constant_cols": constant_cols,
        "max_abs_target_corr": round(max_abs_target_corr, 4),
        "max_corr_feature": max_corr_feature,
    }


def build_preprocessor(cat_cols: list[str], num_cols: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        verbose_feature_names_out=False,
    )
