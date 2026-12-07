"""Run WeatherMind AI end-to-end ML pipeline stages on real meteorological observations.

Usage:
    python scripts/run_pipeline.py --days 365 --fast
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.data_ingestion.pipeline import ingest_historical_data  # noqa: E402
from app.ml.preprocessing.cleaner import clean_and_validate  # noqa: E402
from app.ml.preprocessing.eda import generate_eda_report  # noqa: E402
from app.ml.training.orchestrator import run_training_pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=365, help="Historical lookback window in days")
    ap.add_argument("--stations", nargs="*", default=None, help="Station codes (default: all 13 Tamil Nadu/India/Intl stations)")
    ap.add_argument("--provider", default="open_meteo_archive")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--skip-ingest", action="store_true")
    args = ap.parse_args()

    if not args.skip_ingest:
        end_d = (date.today() - timedelta(days=5)).isoformat()
        start_d = (date.today() - timedelta(days=args.days + 5)).isoformat()
        print(f"=== STAGE 1: Ingesting real data ({start_d} .. {end_d}) via {args.provider} ===")
        ing = ingest_historical_data(
            station_codes=args.stations,
            start_date=start_d,
            end_date=end_d,
            provider_name=args.provider,
            incremental=True,
        )
        print(json.dumps(ing, indent=2))

    print("=== STAGE 2: Cleaning, validation, & EDA ===")
    qual = clean_and_validate()
    print("Quality:", json.dumps({k: qual[k] for k in ("initial_rows", "duplicate_rows_removed", "intermediate_rows", "processed_rows", "locations")}, indent=2))
    eda = generate_eda_report()
    print("EDA report saved; charts:", eda["generated_charts"])

    print("=== STAGES 3-6: Feature engineering, Optuna training, TS & Anomaly models, Evaluation & SHAP ===")
    rep = run_training_pipeline(
        fast=args.fast,
        n_trials=args.trials,
        use_mlflow=not args.no_mlflow,
        log_cb=lambda msg: print(" ", msg),
    )
    print(f"Training completed: version={rep['version']} validation_passed={rep['validation_gate']['passed']}")
    print("Best temperature model:", rep["tabular"]["regression"]["temperature"]["best_model"])
    print("Best sequence model:", rep["timeseries"].get("best_sequence_model"))


if __name__ == "__main__":
    main()
