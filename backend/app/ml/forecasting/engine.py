"""Stage 7: Forecasting engine loading trained models, computing uncertainty, and generating SHAP explanations."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import torch

from ...core.config import settings
from ..explainability.shap_explainer import explain_prediction
from ..feature_engineering.features import FEATURE_COLUMNS, build_inference_row_from_history, engineer_features_only
from ..training.anomaly import ANOMALY_FEATURES, WeatherAutoencoder
from ..training.orchestrator import load_registry
from ..training.timeseries import GRUForecaster, LSTMForecaster, SEQ_INPUT_COLS, SEQ_TARGET_COLS, TemporalFusionTransformer


class ModelNotLoadedError(RuntimeError):
    pass


class WeatherMindEngine:
    def __init__(self, models_dir: Path | None = None):
        self.models_dir = models_dir or settings.models_dir
        self.registry = load_registry(self.models_dir)
        active_dir = self.registry.get("active_dir")
        if not active_dir or not Path(active_dir).exists():
            raise ModelNotLoadedError("No validated model version promoted in models/registry.json. Run training first.")
        self.version: str = self.registry["active_version"]
        self.ver_dir = Path(active_dir)

        eval_path = self.ver_dir / "evaluation_report.json"
        self.evaluation: Dict[str, Any] = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
        self.features: List[str] = self.evaluation.get("features", list(FEATURE_COLUMNS))

        self.reg_models: Dict[str, Any] = {}
        for p in self.ver_dir.glob("best_reg_*.joblib"):
            task = p.stem.replace("best_reg_", "")
            self.reg_models[task] = joblib.load(p)

        self.clf_models: Dict[str, Any] = {}
        for p in self.ver_dir.glob("best_clf_*.joblib"):
            task = p.stem.replace("best_clf_", "")
            self.clf_models[task] = joblib.load(p)

        bg_path = self.ver_dir / "shap_background.parquet"
        self.shap_bg = pd.read_parquet(bg_path) if bg_path.exists() else None

        # Anomaly detectors
        anom_path = self.ver_dir / "anomaly_detectors.joblib"
        self.anom_bundle = joblib.load(anom_path) if anom_path.exists() else None
        ae_path = self.ver_dir / "anomaly_autoencoder.pt"
        self.ae_model: Optional[WeatherAutoencoder] = None
        if ae_path.exists():
            ckpt = torch.load(ae_path, map_location="cpu", weights_only=False)
            self.ae_model = WeatherAutoencoder(ckpt["in_dim"])
            self.ae_model.load_state_dict(ckpt["state_dict"])
            self.ae_model.eval()

        # Sequence forecaster
        self.ts_ckpt = None
        self.ts_model = None
        ts_path = self.ver_dir / "best_ts_forecaster.pt"
        if ts_path.exists():
            ckpt = torch.load(ts_path, map_location="cpu", weights_only=False)
            arch = ckpt["arch"]
            in_d = len(ckpt["input_cols"])
            out_d = len(ckpt["target_cols"])
            hor = ckpt["horizon"]
            if arch == "lstm":
                m = LSTMForecaster(in_d, 64, hor, out_d)
            elif arch == "gru":
                m = GRUForecaster(in_d, 64, hor, out_d)
            else:
                m = TemporalFusionTransformer(in_d, 64, 4, hor, out_d)
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            self.ts_ckpt = ckpt
            self.ts_model = m

    def _task_rmse(self, task: str, default: float) -> float:
        try:
            reg = self.evaluation["tabular"]["regression"][task]
            bm = reg["best_model"]
            val = reg["candidates"][bm]["test"]["rmse"]
            return float(val) if val is not None else default
        except Exception:
            return default

    def predict_single_state(self, history_df: pd.DataFrame, include_shap: bool = True) -> Dict[str, Any]:
        """Run all trained tabular + anomaly models on the latest observation row."""
        X_row = build_inference_row_from_history(history_df)
        out: Dict[str, Any] = {"model_version": self.version, "features_used": len(self.features)}

        def _pred_reg(task: str, lo: float | None = None, hi: float | None = None) -> float | None:
            if task not in self.reg_models:
                return None
            v = float(self.reg_models[task].predict(X_row)[0])
            if lo is not None:
                v = max(lo, v)
            if hi is not None:
                v = min(hi, v)
            return round(v, 3)

        def _pred_prob(task: str) -> float | None:
            if task not in self.clf_models:
                return None
            p = float(self.clf_models[task].predict_proba(X_row)[0, 1])
            return round(float(np.clip(p, 0.0, 1.0)), 4)

        temp = _pred_reg("temperature")
        tmax = _pred_reg("tmax_24h")
        tmin = _pred_reg("tmin_24h")
        if tmax is not None and tmin is not None and tmax < tmin:
            tmax, tmin = tmin, tmax
        rain = _pred_reg("rainfall_amount", lo=0.0)
        hum = _pred_reg("humidity", lo=0.0, hi=100.0)
        wind = _pred_reg("wind_speed", lo=0.0)
        pres = _pred_reg("pressure", lo=850.0, hi=1085.0)
        wsin = _pred_reg("wind_dir_sin")
        wcos = _pred_reg("wind_dir_cos")
        wdir = round(float((np.degrees(np.arctan2(wsin, wcos)) + 360.0) % 360.0), 1) if (wsin is not None and wcos is not None) else None

        temp_rmse = self._task_rmse("temperature", 1.2)
        rain_rmse = self._task_rmse("rainfall_amount", 1.5)
        hum_rmse = self._task_rmse("humidity", 5.0)
        wind_rmse = self._task_rmse("wind_speed", 3.0)
        pres_rmse = self._task_rmse("pressure", 1.5)

        out["predictions"] = {
            "temperature_c": temp,
            "temperature_uncertainty_c": round(1.645 * temp_rmse, 2),
            "tmax_24h_c": tmax,
            "tmin_24h_c": tmin,
            "rainfall_mm": rain,
            "rainfall_uncertainty_mm": round(1.645 * rain_rmse, 2),
            "rainfall_probability": _pred_prob("rainfall_classification"),
            "humidity_pct": hum,
            "humidity_uncertainty_pct": round(1.645 * hum_rmse, 2),
            "wind_speed_kmh": wind,
            "wind_uncertainty_kmh": round(1.645 * wind_rmse, 2),
            "wind_direction_deg": wdir,
            "pressure_hpa": pres,
            "pressure_uncertainty_hpa": round(1.645 * pres_rmse, 2),
        }

        out["extreme_weather"] = {
            "heavy_rain_probability": _pred_prob("extreme_heavy_rain"),
            "extreme_rain_probability": _pred_prob("extreme_extreme_rain"),
            "heatwave_probability": _pred_prob("extreme_heatwave"),
            "unusual_temperature_probability": _pred_prob("extreme_unusual_temp"),
            "unusual_wind_probability": _pred_prob("extreme_unusual_wind"),
        }

        out["anomaly"] = self.detect_anomalies(history_df.tail(1))
        if include_shap:
            shap_out: Dict[str, Any] = {}
            if "temperature" in self.reg_models:
                shap_out["temperature"] = explain_prediction(self.reg_models["temperature"], X_row, self.features, self.shap_bg, "°C")
            if "rainfall_amount" in self.reg_models:
                shap_out["rainfall"] = explain_prediction(self.reg_models["rainfall_amount"], X_row, self.features, self.shap_bg, "mm")
            out["explainability"] = shap_out
        return out

    def detect_anomalies(self, obs_df: pd.DataFrame) -> Dict[str, Any]:
        if self.anom_bundle is None or obs_df.empty:
            return {"available": False}
        fe = engineer_features_only(obs_df)
        for c in ANOMALY_FEATURES:
            if c not in fe.columns:
                fe[c] = 0.0
            fe[c] = fe[c].fillna(0.0)
        X = self.anom_bundle["scaler"].transform(fe[ANOMALY_FEATURES].to_numpy(dtype=float))
        iso_flag = bool(self.anom_bundle["iso"].predict(X)[-1] == -1)
        iso_score = float(-self.anom_bundle["iso"].score_samples(X)[-1])
        lof_flag = bool(self.anom_bundle["lof"].predict(X)[-1] == -1)
        lof_score = float(-self.anom_bundle["lof"].score_samples(X)[-1])
        ae_flag, ae_err = False, 0.0
        if self.ae_model is not None:
            with torch.no_grad():
                xt = torch.from_numpy(X[-1:].astype(np.float32))
                ae_err = float(((self.ae_model(xt) - xt) ** 2).mean().item())
            ae_flag = ae_err > float(self.anom_bundle["ae_threshold"])
        votes = int(iso_flag) + int(lof_flag) + int(ae_flag)
        return {
            "available": True,
            "is_anomalous": votes >= 2,
            "consensus_votes": votes,
            "isolation_forest": {"flag": iso_flag, "score": round(iso_score, 4)},
            "local_outlier_factor": {"flag": lof_flag, "score": round(lof_score, 4)},
            "autoencoder": {"flag": ae_flag, "reconstruction_error": round(ae_err, 4), "threshold": round(float(self.anom_bundle["ae_threshold"]), 4)},
        }

    def generate_forecast(
        self,
        history_df: pd.DataFrame,
        future_nwp_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Generate multi-horizon hourly (1h..24h via sequence ML) and 7-day forecasts (ML + NWP inputs)."""
        single = self.predict_single_state(history_df, include_shap=True)
        last_ts = pd.to_datetime(history_df["timestamp"].iloc[-1], utc=True)

        hourly_24h: List[Dict[str, Any]] = []
        seq_arch = "tabular_persistence"
        temp_rmse = self._task_rmse("temperature", 1.2)
        rain_rmse = self._task_rmse("rainfall_amount", 1.5)

        if self.ts_model is not None and self.ts_ckpt is not None and len(history_df) >= self.ts_ckpt["seq_len"]:
            seq_arch = self.ts_ckpt["arch"]
            fe_hist = engineer_features_only(history_df).tail(self.ts_ckpt["seq_len"]).copy()
            for col in SEQ_INPUT_COLS:
                fe_hist[col] = fe_hist[col].fillna(0.0)
            x_seq = self.ts_ckpt["scaler_x"].transform(fe_hist[SEQ_INPUT_COLS].to_numpy(dtype=float))
            with torch.no_grad():
                pred_norm = self.ts_model(torch.from_numpy(x_seq[None, :, :].astype(np.float32))).numpy()[0]
            pred_phys = self.ts_ckpt["scaler_y"].inverse_transform(pred_norm)

            for h in range(len(pred_phys)):
                step_h = h + 1
                ts_h = (last_ts + pd.Timedelta(hours=step_h)).isoformat()
                t_val = float(pred_phys[h, 0])
                h_val = float(np.clip(pred_phys[h, 1], 0.0, 100.0))
                r_val = float(np.clip(pred_phys[h, 2], 0.0, None))
                p_val = float(np.clip(pred_phys[h, 3], 850.0, 1085.0))
                w_val = float(np.clip(pred_phys[h, 4], 0.0, None))
                unc_t = 1.645 * temp_rmse * np.sqrt(step_h / 2.0 + 0.5)
                hourly_24h.append({
                    "horizon_h": step_h,
                    "timestamp": ts_h,
                    "temperature_c": round(t_val, 2),
                    "temp_lower_90": round(t_val - unc_t, 2),
                    "temp_upper_90": round(t_val + unc_t, 2),
                    "humidity_pct": round(h_val, 1),
                    "rainfall_mm": round(r_val, 2),
                    "pressure_hpa": round(p_val, 1),
                    "wind_speed_kmh": round(w_val, 1),
                    "method": f"sequence_{seq_arch}",
                })
        else:
            # Fallback to 1h tabular predictions if history < 48h
            p = single["predictions"]
            hourly_24h.append({
                "horizon_h": 1,
                "timestamp": (last_ts + pd.Timedelta(hours=1)).isoformat(),
                "temperature_c": p["temperature_c"],
                "temp_lower_90": round(p["temperature_c"] - 1.645 * temp_rmse, 2),
                "temp_upper_90": round(p["temperature_c"] + 1.645 * temp_rmse, 2),
                "humidity_pct": p["humidity_pct"],
                "rainfall_mm": p["rainfall_mm"],
                "pressure_hpa": p["pressure_hpa"],
                "wind_speed_kmh": p["wind_speed_kmh"],
                "method": "tabular_1h",
            })

        # Key requested horizon checkpoints (+1h, +3h, +6h, +12h, +24h)
        checkpoints = {}
        for target_h in (1, 3, 6, 12, 24):
            match = next((x for x in hourly_24h if x["horizon_h"] == target_h), None)
            if match:
                checkpoints[f"{target_h}h"] = match

        # 7-day forecast using NWP future features fed into trained tabular models (honest hybrid approach)
        daily_7d: List[Dict[str, Any]] = []
        if future_nwp_df is not None and not future_nwp_df.empty:
            combined = pd.concat([history_df.tail(168), future_nwp_df], ignore_index=True)
            fe_all = engineer_features_only(combined)
            fut_fe = fe_all.tail(len(future_nwp_df)).copy()
            for c in self.features:
                fut_fe[c] = fut_fe[c].fillna(0.0)
            X_fut = fut_fe[self.features]
            if "temperature" in self.reg_models:
                fut_fe["ml_temp_c"] = self.reg_models["temperature"].predict(X_fut)
            else:
                fut_fe["ml_temp_c"] = fut_fe["temperature_c"]
            if "rainfall_amount" in self.reg_models:
                fut_fe["ml_rain_mm"] = np.clip(self.reg_models["rainfall_amount"].predict(X_fut), 0.0, None)
            else:
                fut_fe["ml_rain_mm"] = fut_fe["rainfall_mm"]
            if "humidity" in self.reg_models:
                fut_fe["ml_hum_pct"] = np.clip(self.reg_models["humidity"].predict(X_fut), 0.0, 100.0)
            else:
                fut_fe["ml_hum_pct"] = fut_fe["humidity_pct"]
            if "wind_speed" in self.reg_models:
                fut_fe["ml_wind_kmh"] = np.clip(self.reg_models["wind_speed"].predict(X_fut), 0.0, None)
            else:
                fut_fe["ml_wind_kmh"] = fut_fe["wind_speed_kmh"]

            fut_fe["date"] = pd.to_datetime(fut_fe["timestamp"], utc=True).dt.strftime("%Y-%m-%d")
            for day_str, grp in fut_fe.groupby("date", sort=True):
                daily_7d.append({
                    "date": day_str,
                    "temp_mean_c": round(float(grp["ml_temp_c"].mean()), 2),
                    "temp_max_c": round(float(grp["ml_temp_c"].max()), 2),
                    "temp_min_c": round(float(grp["ml_temp_c"].min()), 2),
                    "rainfall_total_mm": round(float(grp["ml_rain_mm"].sum()), 2),
                    "humidity_mean_pct": round(float(grp["ml_hum_pct"].mean()), 1),
                    "wind_max_kmh": round(float(grp["ml_wind_kmh"].max()), 1),
                    "method": "ml_postprocessed_nwp",
                })
            daily_7d = daily_7d[:7]

        return {
            **single,
            "sequence_model": seq_arch,
            "horizon_checkpoints": checkpoints,
            "hourly_24h": hourly_24h,
            "daily_7d": daily_7d,
            "forecast_note": (
                "1-24h forecasts come directly from the trained sequence model on recent observations; "
                "days 2-7 combine trained ML models with Open-Meteo NWP future atmospheric inputs."
            ),
        }


_engine: Optional[WeatherMindEngine] = None
_lock = threading.Lock()


def get_engine() -> WeatherMindEngine:
    global _engine
    with _lock:
        if _engine is None:
            _engine = WeatherMindEngine()
        return _engine


def reload_engine() -> WeatherMindEngine:
    global _engine
    with _lock:
        _engine = WeatherMindEngine()
        return _engine
