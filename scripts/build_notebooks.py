"""Generate the 8 reproducible Jupyter notebooks in notebooks/."""
from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

HEADER_SETUP = """import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "backend"))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
"""

NOTEBOOKS = {
    "01_data_collection.ipynb": [
        ("# Stage 1: Multi-Source Meteorological Data Collection", "md"),
        (HEADER_SETUP + "from app.ml.data_ingestion.pipeline import get_provider_status, ingest_historical_data, load_manifest\nprint('Providers:', get_provider_status())", "code"),
        ("manifest = load_manifest(ROOT / 'data' / 'raw')\npd.DataFrame(manifest).head(15)", "code"),
    ],
    "02_data_cleaning.ipynb": [
        ("# Stage 2: Data Cleaning, Physical Range Validation & Quality Auditing", "md"),
        (HEADER_SETUP + "import json\nfrom app.ml.preprocessing.cleaner import PHYSICAL_RANGES\nquality = json.loads((ROOT / 'data' / 'intermediate' / 'quality_report.json').read_text())\nprint('Initial rows:', quality['initial_rows'], 'Processed rows:', quality['processed_rows'])\nprint('Range violations:', quality['range_violations'])\nprint('Missingness %:', quality['missing_pct_by_column'])", "code"),
        ("df_proc = pd.read_parquet(ROOT / 'data' / 'processed' / 'observations_processed.parquet')\ndf_proc.describe().T", "code"),
    ],
    "03_exploratory_analysis.ipynb": [
        ("# Stage 2: Comprehensive Exploratory Data Analysis (EDA)", "md"),
        (HEADER_SETUP + "import json\nfrom statsmodels.tsa.seasonal import seasonal_decompose\neda = json.loads((ROOT / 'reports' / 'eda_report.json').read_text())\npd.DataFrame(eda['location_comparison'])", "code"),
        ("df = pd.read_parquet(ROOT / 'data' / 'processed' / 'observations_processed.parquet')\ncorr = df[['temperature_c','humidity_pct','rainfall_mm','pressure_hpa','wind_speed_kmh']].corr()\nplt.figure(figsize=(7,5)); sns.heatmap(corr, annot=True, cmap='RdBu_r', center=0); plt.title('Weather Correlation Matrix'); plt.show()", "code"),
    ],
    "04_feature_engineering.ipynb": [
        ("# Stage 3: Leak-Free Meteorological Feature Engineering", "md"),
        (HEADER_SETUP + "from app.ml.feature_engineering.features import FEATURE_COLUMNS, build_feature_matrix\ndf = pd.read_parquet(ROOT / 'data' / 'processed' / 'observations_processed.parquet')\nfe, cols = build_feature_matrix(df.head(5000))\nprint('Engineered feature count:', len(cols))\nfe[cols[:12]].head()", "code"),
    ],
    "05_temperature_models.ipynb": [
        ("# Stage 4 & 5: Temperature Regression Models (Linear, RF, XGBoost, LightGBM, CatBoost)", "md"),
        (HEADER_SETUP + "import json\nrep = json.loads((ROOT / 'reports' / 'latest_evaluation_report.json').read_text())\ntemp = rep['tabular']['regression']['temperature']\npd.DataFrame({k: v['test'] for k, v in temp['candidates'].items()}).T", "code"),
    ],
    "06_rainfall_models.ipynb": [
        ("# Stage 4 & 5: Rainfall Amount Regression & Rain Event Classification", "md"),
        (HEADER_SETUP + "import json\nrep = json.loads((ROOT / 'reports' / 'latest_evaluation_report.json').read_text())\nrain_reg = rep['tabular']['regression']['rainfall_amount']\nrain_clf = rep['tabular']['classification']['rainfall_classification']\nprint('Regression test metrics:')\ndisplay(pd.DataFrame({k: v['test'] for k, v in rain_reg['candidates'].items()}).T)\nprint('Classification test metrics:')\ndisplay(pd.DataFrame({k: v['test'] for k, v in rain_clf['candidates'].items()}).T)", "code"),
    ],
    "07_time_series_models.ipynb": [
        ("# Stage 5: Time-Series Forecasting (ARIMA, SARIMAX, LSTM, GRU, Temporal Fusion Transformer)", "md"),
        (HEADER_SETUP + "import json\nrep = json.loads((ROOT / 'reports' / 'latest_evaluation_report.json').read_text())\nprint('Statistical TS:', rep['timeseries']['statistical'])\npd.DataFrame({k: v['test_temp_24h'] for k, v in rep['timeseries']['sequence'].items()}).T", "code"),
    ],
    "08_model_evaluation.ipynb": [
        ("# Stage 6: Model Evaluation, Residuals, Seasonal/Spatial Breakdown & SHAP", "md"),
        (HEADER_SETUP + "import json\nrep = json.loads((ROOT / 'reports' / 'latest_evaluation_report.json').read_text())\nbest_t = rep['tabular']['regression']['temperature']['best_model']\ncand = rep['tabular']['regression']['temperature']['candidates'][best_t]\nprint('Walk-forward CV:', rep['walk_forward_cv'])\ndisplay(pd.DataFrame(cand['seasonal_performance']))\ndisplay(pd.DataFrame(cand['location_performance']))\ndisplay(pd.DataFrame(rep['shap_global']['temperature']['top_features']))", "code"),
    ],
}


def build_all():
    NB_DIR.mkdir(parents=True, exist_ok=True)
    for fname, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = [
            nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
            for src, kind in cells
        ]
        nbf.write(nb, NB_DIR / fname)
        print("Wrote", NB_DIR / fname)


if __name__ == "__main__":
    build_all()
