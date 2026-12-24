from dataclasses import dataclass
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from src.config import PROJECT_ROOT
from src.ml.features import TARGET_COL, build_preprocessor

RANDOM_STATE = 42


@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    test_meta: pd.DataFrame


def make_stratified_splits(
    df: pd.DataFrame,
    used_cols: list[str],
    target_col: str = TARGET_COL,
    random_state: int = RANDOM_STATE,
) -> SplitData:
    X = df[used_cols]
    y = df[target_col].to_numpy(dtype=int)
    idx = np.arange(len(df))

    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx, y, test_size=0.30, stratify=y, random_state=random_state
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )

    test_meta = df.iloc[idx_test][["user_id", "monthly_fee_inr", target_col]].reset_index(drop=True)
    return SplitData(
        X_train=X.iloc[idx_train].reset_index(drop=True),
        X_val=X.iloc[idx_val].reset_index(drop=True),
        X_test=X.iloc[idx_test].reset_index(drop=True),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        test_meta=test_meta,
    )


def precision_recall_at_top_k(
    y_true: np.ndarray, y_prob: np.ndarray, top_frac: float = 0.15
) -> tuple[float, float]:
    k = max(1, int(np.ceil(top_frac * len(y_true))))
    top_idx = np.argsort(y_prob)[::-1][:k]
    hits = int(y_true[top_idx].sum())
    total_positives = int(y_true.sum())
    return hits / k, (hits / total_positives if total_positives > 0 else 0.0)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    p15, r15 = precision_recall_at_top_k(y_true, y_prob, top_frac=0.15)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision_at_top15": round(float(p15), 4),
        "recall_at_top15": round(float(r15), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def _build_candidate_models(pos_weight: float) -> dict[str, Any]:
    # Compensate for ~20.5% positive class imbalance across all candidate families
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def train_and_evaluate_models(
    splits: SplitData,
    cat_cols: list[str],
    num_cols: list[str],
    models_dir: Path | None = None,
) -> dict[str, Any]:
    out_dir = models_dir or (PROJECT_ROOT / "models")
    out_dir.mkdir(parents=True, exist_ok=True)

    pos_count = int((splits.y_train == 1).sum())
    neg_count = int((splits.y_train == 0).sum())
    pos_weight = neg_count / max(1, pos_count)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    base_preprocessor = build_preprocessor(cat_cols, num_cols)

    preprocessor: ColumnTransformer = clone(base_preprocessor)
    X_train_proc = preprocessor.fit_transform(splits.X_train)
    X_val_proc = preprocessor.transform(splits.X_val)
    X_test_proc = preprocessor.transform(splits.X_test)
    feature_names = list(preprocessor.get_feature_names_out())

    X_train_proc_df = pd.DataFrame(X_train_proc, columns=feature_names)
    X_val_proc_df = pd.DataFrame(X_val_proc, columns=feature_names)
    X_test_proc_df = pd.DataFrame(X_test_proc, columns=feature_names)

    results: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Any] = {}

    for name, model in _build_candidate_models(pos_weight).items():
        cv_roc, cv_pr = [], []
        for tr_idx, va_idx in skf.split(splits.X_train, splits.y_train):
            fold_prep = clone(base_preprocessor)
            X_tr_f = pd.DataFrame(
                fold_prep.fit_transform(splits.X_train.iloc[tr_idx]),
                columns=fold_prep.get_feature_names_out(),
            )
            X_va_f = pd.DataFrame(
                fold_prep.transform(splits.X_train.iloc[va_idx]),
                columns=fold_prep.get_feature_names_out(),
            )
            fold_model = clone(model)
            fold_model.fit(X_tr_f, splits.y_train[tr_idx])
            va_prob = fold_model.predict_proba(X_va_f)[:, 1]
            cv_roc.append(roc_auc_score(splits.y_train[va_idx], va_prob))
            cv_pr.append(average_precision_score(splits.y_train[va_idx], va_prob))

        final_model = clone(model)
        final_model.fit(X_train_proc_df, splits.y_train)

        val_prob = final_model.predict_proba(X_val_proc_df)[:, 1]
        test_prob = final_model.predict_proba(X_test_proc_df)[:, 1]

        results[name] = {
            "cv_roc_auc_mean": round(float(np.mean(cv_roc)), 4),
            "cv_pr_auc_mean": round(float(np.mean(cv_pr)), 4),
            "val": evaluate_predictions(splits.y_val, val_prob),
            "test": evaluate_predictions(splits.y_test, test_prob),
        }
        fitted_models[name] = final_model

    # Prefer PR-AUC under class imbalance; break ties with lower Brier calibration error
    best_name = max(
        results.keys(),
        key=lambda m: (results[m]["val"]["pr_auc"], -results[m]["val"]["brier_score"]),
    )
    best_model = fitted_models[best_name]

    joblib.dump(best_model, out_dir / "best_model.joblib")
    joblib.dump(preprocessor, out_dir / "preprocessor.joblib")

    return {
        "best_model_name": best_name,
        "best_model": best_model,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "metrics": results,
        "X_test_proc": X_test_proc_df,
        "test_prob": best_model.predict_proba(X_test_proc_df)[:, 1],
    }
