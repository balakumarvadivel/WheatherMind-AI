"""Stage 5: Weather anomaly detection models (Isolation Forest, LOF, PyTorch Autoencoder)."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from .splits import ChronologicalSplit

log = logging.getLogger("weathermind.training.anomaly")

ANOMALY_FEATURES: List[str] = [
    "temperature_c",
    "humidity_pct",
    "rainfall_mm",
    "pressure_hpa",
    "wind_speed_kmh",
    "temp_diff_1h",
    "pressure_diff_1h",
    "humidity_diff_1h",
]


class WeatherAutoencoder(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim, 16), nn.GELU(), nn.Linear(16, 4))
        self.decoder = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, in_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def train_anomaly_models(
    split: ChronologicalSplit,
    artifacts_dir: Path,
    fast: bool = False,
    log_cb: Callable[[str], None] | None = None,
) -> Dict[str, Any]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(split.train[ANOMALY_FEATURES].to_numpy(dtype=float))
    X_va = scaler.transform(split.val[ANOMALY_FEATURES].to_numpy(dtype=float))
    X_te = scaler.transform(split.test[ANOMALY_FEATURES].to_numpy(dtype=float))

    # Subsample LOF training matrix for fast O(N) inference
    lof_n = min(len(X_tr), 6000 if fast else 15000)
    X_lof_tr = X_tr[-lof_n:]

    # 1. Isolation Forest
    t0 = time.time()
    iso = IsolationForest(n_estimators=120 if fast else 200, contamination=0.02, random_state=42, n_jobs=2)
    iso.fit(X_tr)
    iso_pred_te = (iso.predict(X_te) == -1).astype(int)
    iso_score_te = -iso.score_samples(X_te)
    iso_s = round(time.time() - t0, 2)

    # 2. Local Outlier Factor (novelty=True)
    t0 = time.time()
    lof = LocalOutlierFactor(n_neighbors=25, contamination=0.02, novelty=True, n_jobs=2)
    lof.fit(X_lof_tr)
    lof_pred_te = (lof.predict(X_te) == -1).astype(int)
    lof_score_te = -lof.score_samples(X_te)
    lof_s = round(time.time() - t0, 2)

    # 3. PyTorch Autoencoder
    t0 = time.time()
    torch.manual_seed(42)
    ae = WeatherAutoencoder(len(ANOMALY_FEATURES))
    opt = torch.optim.Adam(ae.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr.astype(np.float32)))
    loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)
    for _ep in range(6 if fast else 15):
        ae.train()
        for (bx,) in loader:
            opt.zero_grad()
            loss = loss_fn(ae(bx), bx)
            loss.backward()
            opt.step()

    ae.eval()
    with torch.no_grad():
        va_rec = ((ae(torch.from_numpy(X_va.astype(np.float32))) - torch.from_numpy(X_va.astype(np.float32))) ** 2).mean(dim=1).numpy()
        te_rec = ((ae(torch.from_numpy(X_te.astype(np.float32))) - torch.from_numpy(X_te.astype(np.float32))) ** 2).mean(dim=1).numpy()
    ae_thresh = float(np.quantile(va_rec, 0.98))
    ae_pred_te = (te_rec > ae_thresh).astype(int)
    ae_s = round(time.time() - t0, 2)

    consensus = ((iso_pred_te + lof_pred_te + ae_pred_te) >= 2).astype(int)

    joblib.dump({"scaler": scaler, "iso": iso, "lof": lof, "features": ANOMALY_FEATURES, "ae_threshold": ae_thresh}, artifacts_dir / "anomaly_detectors.joblib")
    torch.save({"state_dict": ae.state_dict(), "in_dim": len(ANOMALY_FEATURES), "threshold": ae_thresh}, artifacts_dir / "anomaly_autoencoder.pt")

    res = {
        "features": ANOMALY_FEATURES,
        "isolation_forest": {"fit_seconds": iso_s, "test_anomaly_rate": round(float(iso_pred_te.mean()), 4), "mean_score": round(float(iso_score_te.mean()), 4)},
        "local_outlier_factor": {"fit_seconds": lof_s, "test_anomaly_rate": round(float(lof_pred_te.mean()), 4), "mean_score": round(float(lof_score_te.mean()), 4)},
        "autoencoder": {"fit_seconds": ae_s, "threshold_98pct": round(ae_thresh, 4), "test_anomaly_rate": round(float(ae_pred_te.mean()), 4), "mean_recon_error": round(float(te_rec.mean()), 4)},
        "consensus_anomaly_rate": round(float(consensus.mean()), 4),
    }
    if log_cb:
        log_cb(f"[ANOMALY] ISO={res['isolation_forest']['test_anomaly_rate']:.2%} LOF={res['local_outlier_factor']['test_anomaly_rate']:.2%} AE={res['autoencoder']['test_anomaly_rate']:.2%} consensus={res['consensus_anomaly_rate']:.2%}")
    return res
