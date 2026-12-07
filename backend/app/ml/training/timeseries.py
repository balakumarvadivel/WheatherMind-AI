"""Stage 5: Time-series forecasting models (ARIMA, SARIMAX, LSTM, GRU, Temporal Fusion Transformer)."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..evaluation.metrics import regression_metrics
from .splits import ChronologicalSplit

log = logging.getLogger("weathermind.training.timeseries")

SEQ_INPUT_COLS = [
    "temperature_c",
    "humidity_pct",
    "rainfall_mm",
    "pressure_hpa",
    "wind_speed_kmh",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "latitude",
    "longitude",
]
SEQ_TARGET_COLS = ["temperature_c", "humidity_pct", "rainfall_mm", "pressure_hpa", "wind_speed_kmh"]


class LSTMForecaster(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, horizon: int = 24, out_dim: int = 5):
        super().__init__()
        self.horizon = horizon
        self.out_dim = out_dim
        self.lstm = nn.LSTM(in_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, horizon * out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        pred = self.head(out[:, -1, :])
        return pred.view(-1, self.horizon, self.out_dim)


class GRUForecaster(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, horizon: int = 24, out_dim: int = 5):
        super().__init__()
        self.horizon = horizon
        self.out_dim = out_dim
        self.gru = nn.GRU(in_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, horizon * out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        pred = self.head(out[:, -1, :])
        return pred.view(-1, self.horizon, self.out_dim)


class GatedResidualNetwork(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.gate = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.fc2(self.elu(self.fc1(x))))
        g = torch.sigmoid(self.gate(h))
        return self.norm(x + g * h)


class TemporalFusionTransformer(nn.Module):
    """Compact PyTorch Temporal Fusion Transformer (GRN + LSTM encoder + Multihead Self-Attention)."""

    def __init__(self, in_dim: int, d_model: int = 64, n_heads: int = 4, horizon: int = 24, out_dim: int = 5):
        super().__init__()
        self.horizon = horizon
        self.out_dim = out_dim
        self.input_proj = nn.Linear(in_dim, d_model)
        self.var_grn = GatedResidualNetwork(d_model)
        self.encoder = nn.LSTM(d_model, d_model, num_layers=1, batch_first=True)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=0.1, batch_first=True)
        self.post_attn_grn = GatedResidualNetwork(d_model)
        self.head = nn.Linear(d_model, horizon * out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.var_grn(self.input_proj(x))
        enc, _ = self.encoder(emb)
        attn_out, _ = self.attn(enc, enc, enc)
        fused = self.post_attn_grn(enc + attn_out)
        pred = self.head(fused[:, -1, :])
        return pred.view(-1, self.horizon, self.out_dim)


def _build_windows(
    df: pd.DataFrame,
    scaler_x: StandardScaler,
    scaler_y: StandardScaler,
    seq_len: int,
    horizon: int,
    stride: int,
    max_windows: int,
) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for _, grp in df.groupby("location_code", sort=False):
        grp = grp.sort_values("timestamp")
        if len(grp) < seq_len + horizon:
            continue
        x_arr = scaler_x.transform(grp[SEQ_INPUT_COLS].to_numpy(dtype=float))
        y_arr = scaler_y.transform(grp[SEQ_TARGET_COLS].to_numpy(dtype=float))
        for i in range(seq_len, len(grp) - horizon + 1, stride):
            xs.append(x_arr[i - seq_len : i])
            ys.append(y_arr[i : i + horizon])
            if len(xs) >= max_windows:
                return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)
    if not xs:
        return np.empty((0, seq_len, len(SEQ_INPUT_COLS)), dtype=np.float32), np.empty((0, horizon, len(SEQ_TARGET_COLS)), dtype=np.float32)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def _train_statistical_ts(split: ChronologicalSplit, artifacts_dir: Path, log_cb: Callable[[str], None] | None) -> Dict[str, Any]:
    """Fit ARIMA and SARIMAX on primary station daily temperature series using chronological train+val -> test."""
    primary_code = "TN-CHN" if "TN-CHN" in split.train["location_code"].unique() else split.train["location_code"].iloc[0]

    def _daily(df: pd.DataFrame) -> pd.Series:
        s = df[df["location_code"] == primary_code].set_index("timestamp")["temperature_c"].resample("1D").mean().dropna()
        return s

    tr_s = pd.concat([_daily(split.train), _daily(split.val)])
    te_s = _daily(split.test)
    results: Dict[str, Any] = {}
    if len(tr_s) < 30 or len(te_s) < 5:
        return results

    eval_steps = min(len(te_s), 30)
    y_test = te_s.iloc[:eval_steps].to_numpy(dtype=float)

    for name, builder in [
        ("arima", lambda s: ARIMA(s, order=(2, 1, 2)).fit()),
        ("sarimax", lambda s: SARIMAX(s, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)),
    ]:
        t0 = time.time()
        try:
            fit = builder(tr_s.to_numpy(dtype=float))
            fc = np.asarray(fit.forecast(steps=eval_steps), dtype=float)
            m = regression_metrics(y_test, fc)
            results[name] = {
                "station": primary_code,
                "horizon_days": eval_steps,
                "fit_seconds": round(time.time() - t0, 2),
                "test": m,
            }
            joblib.dump({"model_name": name, "station": primary_code, "aic": float(fit.aic), "params": fit.params.tolist()}, artifacts_dir / f"ts_{name}.joblib")
            if log_cb:
                log_cb(f"[TS {name.upper()}] station={primary_code} ({eval_steps}d): rmse={m['rmse']} mae={m['mae']}")
        except Exception as exc:
            log.warning("Statistical TS %s failed: %s", name, exc)
    return results


def train_timeseries_models(
    split: ChronologicalSplit,
    artifacts_dir: Path,
    seq_len: int = 48,
    horizon: int = 24,
    fast: bool = False,
    log_cb: Callable[[str], None] | None = None,
) -> Dict[str, Any]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    stat_res = _train_statistical_ts(split, artifacts_dir, log_cb)

    scaler_x = StandardScaler().fit(split.train[SEQ_INPUT_COLS].to_numpy(dtype=float))
    scaler_y = StandardScaler().fit(split.train[SEQ_TARGET_COLS].to_numpy(dtype=float))

    stride = 6 if fast else 3
    X_tr, y_tr = _build_windows(split.train, scaler_x, scaler_y, seq_len, horizon, stride=stride, max_windows=6000 if fast else 24000)
    X_va, y_va = _build_windows(split.val, scaler_x, scaler_y, seq_len, horizon, stride=stride, max_windows=2000 if fast else 6000)
    X_te, y_te = _build_windows(split.test, scaler_x, scaler_y, seq_len, horizon, stride=stride, max_windows=2000 if fast else 6000)

    if len(X_tr) < 32 or len(X_va) < 8 or len(X_te) < 8:
        log.warning("Insufficient sequence windows for deep TS training (tr=%d, va=%d, te=%d)", len(X_tr), len(X_va), len(X_te))
        return {"statistical": stat_res, "sequence": {}, "best_sequence_model": None}

    device = torch.device("cpu")
    epochs = 6 if fast else 14
    batch_size = 128

    candidates = {
        "lstm": lambda: LSTMForecaster(len(SEQ_INPUT_COLS), 64, horizon, len(SEQ_TARGET_COLS)),
        "gru": lambda: GRUForecaster(len(SEQ_INPUT_COLS), 64, horizon, len(SEQ_TARGET_COLS)),
        "temporal_fusion_transformer": lambda: TemporalFusionTransformer(len(SEQ_INPUT_COLS), 64, 4, horizon, len(SEQ_TARGET_COLS)),
    }

    seq_results: Dict[str, Any] = {}
    best_name = None
    best_val_loss = float("inf")
    best_state = None

    tr_ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    tr_loader = torch.utils.data.DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    xva_t, yva_t = torch.from_numpy(X_va).to(device), torch.from_numpy(y_va).to(device)
    xte_t = torch.from_numpy(X_te).to(device)

    for name, ctor in candidates.items():
        t0 = time.time()
        torch.manual_seed(42)
        model = ctor().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        loss_fn = nn.SmoothL1Loss()

        best_ep_loss = float("inf")
        best_weights = None
        patience, stale = 3, 0

        for _ep in range(epochs):
            model.train()
            for bx, by in tr_loader:
                opt.zero_grad()
                loss = loss_fn(model(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            with torch.no_grad():
                vloss = float(loss_fn(model(xva_t), yva_t).item())
            if vloss < best_ep_loss - 1e-4:
                best_ep_loss = vloss
                best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        if best_weights is not None:
            model.load_state_dict(best_weights)
        model.eval()
        with torch.no_grad():
            pred_te_norm = model(xte_t).numpy()

        # Inverse transform targets back to physical units
        n_te = len(pred_te_norm)
        pred_phys = scaler_y.inverse_transform(pred_te_norm.reshape(-1, len(SEQ_TARGET_COLS))).reshape(n_te, horizon, len(SEQ_TARGET_COLS))
        true_phys = scaler_y.inverse_transform(y_te.reshape(-1, len(SEQ_TARGET_COLS))).reshape(n_te, horizon, len(SEQ_TARGET_COLS))

        # Evaluate temperature at +1h, +6h, +24h and overall
        temp_1h = regression_metrics(true_phys[:, 0, 0], pred_phys[:, 0, 0])
        temp_6h = regression_metrics(true_phys[:, min(5, horizon - 1), 0], pred_phys[:, min(5, horizon - 1), 0])
        temp_24h = regression_metrics(true_phys[:, -1, 0], pred_phys[:, -1, 0])
        rain_24h = regression_metrics(true_phys[:, :, 2].ravel(), np.clip(pred_phys[:, :, 2].ravel(), 0, None))
        hum_24h = regression_metrics(true_phys[:, :, 1].ravel(), np.clip(pred_phys[:, :, 1].ravel(), 0, 100))

        ckpt_path = artifacts_dir / f"ts_{name}.pt"
        torch.save({"arch": name, "state_dict": model.state_dict(), "seq_len": seq_len, "horizon": horizon}, ckpt_path)

        seq_results[name] = {
            "fit_seconds": round(time.time() - t0, 2),
            "val_loss": round(best_ep_loss, 4),
            "test_temp_1h": temp_1h,
            "test_temp_6h": temp_6h,
            "test_temp_24h": temp_24h,
            "test_rainfall": rain_24h,
            "test_humidity": hum_24h,
            "checkpoint_path": str(ckpt_path),
        }
        if log_cb:
            log_cb(f"[TS {name}] val_loss={best_ep_loss:.4f} | T+1h RMSE={temp_1h['rmse']} T+6h RMSE={temp_6h['rmse']} T+24h RMSE={temp_24h['rmse']}")

        if best_ep_loss < best_val_loss:
            best_val_loss = best_ep_loss
            best_name = name
            best_state = model.state_dict()

    if best_name is not None and best_state is not None:
        torch.save(
            {
                "arch": best_name,
                "state_dict": best_state,
                "seq_len": seq_len,
                "horizon": horizon,
                "input_cols": SEQ_INPUT_COLS,
                "target_cols": SEQ_TARGET_COLS,
                "scaler_x": scaler_x,
                "scaler_y": scaler_y,
            },
            artifacts_dir / "best_ts_forecaster.pt",
        )

    return {"statistical": stat_res, "sequence": seq_results, "best_sequence_model": best_name}
