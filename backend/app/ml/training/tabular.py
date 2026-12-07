"""Stages 4 & 5: Tabular multi-task model training with Optuna, early stopping, and validation selection."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping as lgb_early_stopping, log_evaluation
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from ..evaluation.metrics import (
    actual_vs_predicted_sample,
    classification_metrics,
    location_breakdown,
    regression_metrics,
    residual_histogram,
    seasonal_breakdown,
)
from .splits import ChronologicalSplit

optuna.logging.set_verbosity(optuna.logging.WARNING)
log = logging.getLogger("weathermind.training.tabular")


def _fit_regressor_with_es(
    model_type: str,
    params: Dict[str, Any],
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
):
    if model_type == "linear_regression":
        m = make_pipeline(StandardScaler(), LinearRegression())
        m.fit(X_tr, y_tr)
        return m
    if model_type == "random_forest":
        m = RandomForestRegressor(n_jobs=2, random_state=42, **params)
        m.fit(X_tr, y_tr)
        return m
    if model_type == "gradient_boosting":
        m = HistGradientBoostingRegressor(random_state=42, early_stopping=True, validation_fraction=0.1, **params)
        m.fit(X_tr, y_tr)
        return m
    if model_type == "xgboost":
        m = XGBRegressor(
            tree_method="hist",
            n_jobs=2,
            random_state=42,
            early_stopping_rounds=25,
            eval_metric="rmse",
            **params,
        )
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        return m
    if model_type == "lightgbm":
        m = LGBMRegressor(n_jobs=2, random_state=42, verbose=-1, **params)
        m.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb_early_stopping(25, verbose=False), log_evaluation(0)],
        )
        return m
    if model_type == "catboost":
        m = CatBoostRegressor(
            random_seed=42,
            verbose=0,
            allow_writing_files=False,
            early_stopping_rounds=25,
            **params,
        )
        m.fit(X_tr, y_tr, eval_set=(X_va, y_va))
        return m
    raise ValueError(f"Unknown regressor type: {model_type}")


def _fit_classifier_with_es(
    model_type: str,
    params: Dict[str, Any],
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
):
    pos = max(1, int((y_tr == 1).sum()))
    neg = max(1, int((y_tr == 0).sum()))
    spw = min(20.0, neg / pos)

    if model_type == "logistic_regression":
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", **params))
        m.fit(X_tr, y_tr)
        return m
    if model_type == "random_forest":
        m = RandomForestClassifier(n_jobs=2, random_state=42, class_weight="balanced_subsample", **params)
        m.fit(X_tr, y_tr)
        return m
    if model_type == "xgboost":
        m = XGBClassifier(
            tree_method="hist",
            n_jobs=2,
            random_state=42,
            early_stopping_rounds=25,
            eval_metric="logloss",
            scale_pos_weight=spw,
            **params,
        )
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        return m
    if model_type == "lightgbm":
        m = LGBMClassifier(n_jobs=2, random_state=42, verbose=-1, class_weight="balanced", **params)
        m.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb_early_stopping(25, verbose=False), log_evaluation(0)],
        )
        return m
    raise ValueError(f"Unknown classifier type: {model_type}")


def _optuna_suggest_reg(trial: optuna.Trial, model_type: str, fast: bool) -> Dict[str, Any]:
    if model_type == "linear_regression":
        return {}
    if model_type == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50 if fast else 100, 90 if fast else 220),
            "max_depth": trial.suggest_int("max_depth", 8, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 10),
        }
    if model_type == "gradient_boosting":
        return {
            "max_iter": trial.suggest_int("max_iter", 80 if fast else 150, 150 if fast else 350),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
        }
    if model_type in ("xgboost", "lightgbm"):
        base = {
            "n_estimators": 160 if fast else 450,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.14, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
        if model_type == "xgboost":
            base["max_depth"] = trial.suggest_int("max_depth", 3, 8)
            base["min_child_weight"] = trial.suggest_int("min_child_weight", 1, 8)
        else:
            base["num_leaves"] = trial.suggest_int("num_leaves", 15, 63)
            base["min_child_samples"] = trial.suggest_int("min_child_samples", 10, 50)
        return base
    if model_type == "catboost":
        return {
            "iterations": 180 if fast else 450,
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.14, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        }
    return {}


def _optuna_suggest_clf(trial: optuna.Trial, model_type: str, fast: bool) -> Dict[str, Any]:
    if model_type == "logistic_regression":
        return {"C": trial.suggest_float("C", 0.05, 5.0, log=True)}
    if model_type == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50 if fast else 100, 90 if fast else 200),
            "max_depth": trial.suggest_int("max_depth", 8, 18),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 10),
        }
    if model_type == "xgboost":
        return {
            "n_estimators": 160 if fast else 400,
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.14, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        }
    if model_type == "lightgbm":
        return {
            "n_estimators": 160 if fast else 400,
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.14, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        }
    return {}


REGRESSION_TASKS: Dict[str, Tuple[str, List[str], bool]] = {
    # task_name: (target_col, candidate_models, clip_non_negative)
    "temperature": ("target_temp_1h", ["linear_regression", "random_forest", "xgboost", "lightgbm", "catboost"], False),
    "tmax_24h": ("target_tmax_24h", ["lightgbm", "xgboost"], False),
    "tmin_24h": ("target_tmin_24h", ["lightgbm", "xgboost"], False),
    "rainfall_amount": ("target_rainfall_1h", ["random_forest", "xgboost", "lightgbm", "catboost"], True),
    "humidity": ("target_humidity_1h", ["random_forest", "xgboost", "lightgbm"], True),
    "wind_speed": ("target_wind_speed_1h", ["random_forest", "gradient_boosting", "xgboost"], True),
    "pressure": ("target_pressure_1h", ["lightgbm", "xgboost"], True),
    "wind_dir_sin": ("target_wind_dir_sin_1h", ["lightgbm"], False),
    "wind_dir_cos": ("target_wind_dir_cos_1h", ["lightgbm"], False),
}

CLASSIFICATION_TASKS: Dict[str, Tuple[str, List[str]]] = {
    "rainfall_classification": ("target_rain_event_1h", ["logistic_regression", "random_forest", "xgboost", "lightgbm"]),
    "extreme_heavy_rain": ("target_heavy_rain_24h", ["lightgbm", "xgboost"]),
    "extreme_extreme_rain": ("target_extreme_rain_24h", ["lightgbm", "xgboost"]),
    "extreme_heatwave": ("target_heatwave_24h", ["lightgbm", "xgboost"]),
    "extreme_unusual_temp": ("target_unusual_temp_1h", ["lightgbm", "xgboost"]),
    "extreme_unusual_wind": ("target_unusual_wind_1h", ["lightgbm", "xgboost"]),
}


def train_all_tabular_tasks(
    split: ChronologicalSplit,
    feature_cols: List[str],
    artifacts_dir: Path,
    n_trials: int = 5,
    fast: bool = False,
    log_cb: Callable[[str], None] | None = None,
) -> Dict[str, Any]:
    """Train all regression & classification models with Optuna tuning and chronological validation selection."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = artifacts_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    X_tr, X_va, X_te = split.train[feature_cols], split.val[feature_cols], split.test[feature_cols]
    # Subsample tuning subset slightly if huge, always fit final on full X_tr
    tune_n = min(len(X_tr), 15000 if fast else 35000)
    X_tr_tune = X_tr.iloc[-tune_n:]

    summary: Dict[str, Any] = {"regression": {}, "classification": {}}

    # 1. Regression tasks
    for task_name, (target_col, candidates, clip_nn) in REGRESSION_TASKS.items():
        if target_col not in split.train.columns:
            continue
        y_tr = split.train[target_col].to_numpy(dtype=float)
        y_va = split.val[target_col].to_numpy(dtype=float)
        y_te = split.test[target_col].to_numpy(dtype=float)
        y_tr_tune = y_tr[-tune_n:]

        task_results: Dict[str, Any] = {}
        best_name = None
        best_val_rmse = float("inf")
        best_model = None
        best_params: Dict[str, Any] = {}

        for mtype in candidates:
            t0 = time.time()
            trials_for_model = 1 if mtype == "linear_regression" else (2 if fast else n_trials)

            def objective(trial: optuna.Trial, mt=mtype) -> float:
                p = _optuna_suggest_reg(trial, mt, fast)
                m = _fit_regressor_with_es(mt, p, X_tr_tune, y_tr_tune, X_va, y_va)
                pred_v = m.predict(X_va)
                if clip_nn:
                    pred_v = np.clip(pred_v, 0.0, 100.0 if task_name == "humidity" else None)
                return float(np.sqrt(np.mean((y_va - pred_v) ** 2)))

            study = optuna.create_study(direction="minimize")
            study.optimize(objective, n_trials=trials_for_model)
            params = study.best_params if mtype != "linear_regression" else {}
            # Merge fixed defaults (like n_estimators / iterations)
            fixed_defaults = {
                k: v for k, v in _optuna_suggest_reg(optuna.trial.FixedTrial(params), mtype, fast).items()
            }
            full_params = {**fixed_defaults, **params}

            model = _fit_regressor_with_es(mtype, full_params, X_tr, y_tr, X_va, y_va)
            fit_s = round(time.time() - t0, 2)

            val_pred = model.predict(X_va)
            test_pred = model.predict(X_te)
            if clip_nn:
                hi = 100.0 if task_name == "humidity" else None
                val_pred = np.clip(val_pred, 0.0, hi)
                test_pred = np.clip(test_pred, 0.0, hi)

            val_m = regression_metrics(y_va, val_pred)
            test_m = regression_metrics(y_te, test_pred)

            ckpt_path = ckpt_dir / f"reg_{task_name}_{mtype}.joblib"
            joblib.dump(model, ckpt_path)

            entry = {
                "model_type": mtype,
                "hyperparameters": full_params,
                "fit_seconds": fit_s,
                "validation": val_m,
                "test": test_m,
                "actual_vs_predicted": actual_vs_predicted_sample(
                    y_te, test_pred, split.test["timestamp"], split.test["location_code"], max_points=220
                ),
                "residual_histogram": residual_histogram(y_te, test_pred),
                "seasonal_performance": seasonal_breakdown(split.test, y_te, test_pred),
                "location_performance": location_breakdown(split.test, y_te, test_pred),
                "checkpoint_path": str(ckpt_path),
            }
            task_results[mtype] = entry
            if log_cb:
                log_cb(f"[REG {task_name}] {mtype}: val_rmse={val_m['rmse']} test_rmse={test_m['rmse']} test_mae={test_m['mae']} r2={test_m['r2']}")

            if val_m["rmse"] is not None and val_m["rmse"] < best_val_rmse:
                best_val_rmse = val_m["rmse"]
                best_name = mtype
                best_model = model
                best_params = full_params

        if best_model is not None and best_name is not None:
            best_path = artifacts_dir / f"best_reg_{task_name}.joblib"
            joblib.dump(best_model, best_path)
            summary["regression"][task_name] = {
                "target": target_col,
                "best_model": best_name,
                "best_hyperparameters": best_params,
                "best_artifact": str(best_path),
                "candidates": task_results,
            }

    # 2. Classification tasks
    for task_name, (target_col, candidates) in CLASSIFICATION_TASKS.items():
        if target_col not in split.train.columns:
            continue
        y_tr = split.train[target_col].to_numpy(dtype=int)
        y_va = split.val[target_col].to_numpy(dtype=int)
        y_te = split.test[target_col].to_numpy(dtype=int)
        if len(np.unique(y_tr)) < 2:
            if log_cb:
                log_cb(f"[CLF {task_name}] skipped: single class in training split")
            continue
        y_tr_tune = y_tr[-tune_n:]

        task_results = {}
        best_name = None
        best_val_score = -1.0
        best_model = None
        best_params = {}

        for mtype in candidates:
            t0 = time.time()
            trials_for_model = 2 if fast else max(2, n_trials - 1)

            def objective(trial: optuna.Trial, mt=mtype) -> float:
                p = _optuna_suggest_clf(trial, mt, fast)
                m = _fit_classifier_with_es(mt, p, X_tr_tune, y_tr_tune, X_va, y_va)
                prob = m.predict_proba(X_va)[:, 1]
                cm = classification_metrics(y_va, prob)
                return float(cm["roc_auc"] if cm["roc_auc"] is not None else cm["f1"])

            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=trials_for_model)
            params = study.best_params
            fixed_defaults = _optuna_suggest_clf(optuna.trial.FixedTrial(params), mtype, fast)
            full_params = {**fixed_defaults, **params}

            model = _fit_classifier_with_es(mtype, full_params, X_tr, y_tr, X_va, y_va)
            fit_s = round(time.time() - t0, 2)

            val_prob = model.predict_proba(X_va)[:, 1]
            test_prob = model.predict_proba(X_te)[:, 1]
            val_m = classification_metrics(y_va, val_prob)
            test_m = classification_metrics(y_te, test_prob)

            ckpt_path = ckpt_dir / f"clf_{task_name}_{mtype}.joblib"
            joblib.dump(model, ckpt_path)

            entry = {
                "model_type": mtype,
                "hyperparameters": full_params,
                "fit_seconds": fit_s,
                "validation": val_m,
                "test": test_m,
                "checkpoint_path": str(ckpt_path),
            }
            task_results[mtype] = entry
            if log_cb:
                log_cb(f"[CLF {task_name}] {mtype}: val_auc={val_m['roc_auc']} test_auc={test_m['roc_auc']} test_f1={test_m['f1']}")

            score = val_m["roc_auc"] if val_m["roc_auc"] is not None else val_m["f1"]
            if score is not None and score > best_val_score:
                best_val_score = score
                best_name = mtype
                best_model = model
                best_params = full_params

        if best_model is not None and best_name is not None:
            best_path = artifacts_dir / f"best_clf_{task_name}.joblib"
            joblib.dump(best_model, best_path)
            summary["classification"][task_name] = {
                "target": target_col,
                "best_model": best_name,
                "best_hyperparameters": best_params,
                "best_artifact": str(best_path),
                "candidates": task_results,
            }

    return summary
