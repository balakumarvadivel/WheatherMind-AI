# WeatherMind AI – End-to-End Machine Learning Weather Forecasting Platform

WeatherMind AI is a full-stack meteorological data engineering, machine learning, time-series forecasting, anomaly detection, and model-monitoring platform built with Python, FastAPI, Scikit-learn, XGBoost, LightGBM, CatBoost, PyTorch, Statsmodels, Optuna, SHAP, MLflow, PostgreSQL, and React + TypeScript.

## Architecture & Repository Layout

```text
weathermind-ai/
├── backend/
│   ├── app/
│   │   ├── api/                # Modular FastAPI routers (auth, locations, weather, predictions, models, analytics, data)
│   │   ├── core/               # Settings, PBKDF2/JWT RBAC security, Tamil Nadu/India/International station metadata
│   │   ├── database/           # SQLAlchemy ORM (12 normalized tables) targeting PostgreSQL
│   │   ├── schemas/            # Pydantic request/response schemas
│   │   ├── services/           # Persistence, forecast evaluation, live/archive history bridge
│   │   └── ml/
│   │       ├── data_ingestion/     # Open-Meteo Archive/Forecast, NASA POWER, Copernicus ERA5, NOAA CDO, IMD
│   │       ├── preprocessing/      # Physical range validation, gap auditing, EDA & seasonal decomposition
│   │       ├── feature_engineering/# 64 leak-free lag, rolling, gradient, cyclic & spatial features
│   │       ├── training/           # Optuna HPO, early stopping, tabular + ARIMA/SARIMAX/LSTM/GRU/TFT + ISO/LOF/AE
│   │       ├── evaluation/         # MAE, RMSE, R², bias, MAPE, F1, ROC-AUC, PR-AUC, seasonal & spatial breakdown
│   │       ├── forecasting/        # Multi-horizon +1h/+3h/+6h/+12h/+24h & 7-day post-processed forecasting engine
│   │       ├── explainability/     # Global & local SHAP attribution
│   │       └── monitoring/         # PSI data drift, forecast-vs-observed error tracking, retraining advice
│   └── tests/                  # Automated pytest suite (cleaning, leakage, training, forecasting, API/RBAC)
├── data/
│   ├── raw/                    # Untouched provider Parquet archives + provenance_manifest.json
│   ├── intermediate/           # Hourly-aligned observations (missing preserved as NaN) + quality_report.json
│   └── processed/              # Validated dataset with IMD-aligned extreme-weather labels
├── notebooks/                  # 01_data_collection.ipynb through 08_model_evaluation.ipynb
├── models/                     # Versioned model artifacts + validation-gated registry.json
├── reports/                    # eda_report.json, latest_evaluation_report.json, PNG charts
├── scripts/                    # CLI pipeline & notebook builders
├── frontend/                   # 14-page React + TypeScript + Tailwind + Recharts + Leaflet UI
├── docker/                     # Backend & Frontend Dockerfiles + nginx proxy
└── docker-compose.yml
```

## Quick Start (Local)

### 1. Configure Environment & PostgreSQL
1. Create a PostgreSQL database named `weathermind`:
   ```sql
   CREATE DATABASE weathermind;
   ```
2. Copy `.env.example` to `.env` and set `DATABASE_URL` with your PostgreSQL credentials (and optional `CDSAPI_KEY`, `NOAA_CDO_TOKEN`, `IMD_API_BASE_URL`).

### 2. Install Dependencies
```bash
python -m venv .venv
.\.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

cd frontend && npm install && cd ..
```

### 3. Run Real-Data Ingestion, EDA & Training Pipeline
```bash
# Downloads real hourly weather from Open-Meteo Archive (falls back to NASA POWER if needed),
# runs cleaning + EDA, trains tabular + ARIMA/SARIMAX/LSTM/GRU/TFT + anomaly models, and logs to MLflow:
python scripts/run_pipeline.py --days 365 --fast --trials 3
```
Omit `--fast` and increase `--trials 10` for full hyperparameter search.

### 4. Start Backend & Frontend
```bash
# Terminal 1 (Backend API on port 8002, docs at /docs)
cd backend && ..\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8002

# Terminal 2 (Frontend on port 5175)
cd frontend && npm run dev
```

### 5. Run Automated Tests & Notebooks
```bash
cd backend && ..\.venv\Scripts\python -m pytest tests -q
```
Build/execute notebooks via `scripts/build_notebooks.py` and `jupyter nbconvert --execute`.

### Default RBAC Accounts (seeded on first startup)
- **Admin:** `admin@weathermind.ai` / `WeatherMindAdmin!2026`
- **Analyst:** `analyst@weathermind.ai` / `WeatherMindAnalyst!2026`
(Self-registered users receive `viewer` role; administrative model training and data ingestion require `admin` or `analyst`.)
