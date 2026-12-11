"""Central configuration: paths, column names and experiment settings.

The raw-data folder can be changed without editing code by setting the
CMAPSS_DATA_DIR environment variable (no personal paths are hardcoded).
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = Path(
    os.environ.get("CMAPSS_DATA_DIR", PROJECT_ROOT / "data" / "raw" / "NASA_CMAPSS")
)
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"

MODEL_PATH = MODELS_DIR / "rul_model.joblib"
METRICS_PATH = RESULTS_DIR / "metrics.json"
COMPARISON_PATH = RESULTS_DIR / "model_comparison.csv"
TEST_PREDICTIONS_PATH = RESULTS_DIR / "test_predictions.csv"
SENSOR_SUMMARY_PATH = RESULTS_DIR / "sensor_summary.csv"
REPORT_PATH = REPORTS_DIR / "report.md"

# ----------------------------------------------------------- experiment
SUBSET = "FD001"          # start with FD001 only; do not mix subsets
SEED = 42                 # random seed used everywhere
VAL_FRACTION = 0.2        # share of training ENGINES held out for validation
RUL_CAP = 125             # cap for the capped RUL target (an experiment)
ROLLING_WINDOW = 5        # trailing window (cycles) for rolling features
CONSTANT_STD_TOLERANCE = 1e-6  # sensors with std <= this are treated as constant

# -------------------------------------------------------------- columns
ID_COLUMN = "unit"
CYCLE_COLUMN = "cycle"
SETTING_COLUMNS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLUMNS = [f"s_{i}" for i in range(1, 22)]
COLUMN_NAMES = [ID_COLUMN, CYCLE_COLUMN] + SETTING_COLUMNS + SENSOR_COLUMNS  # 26 columns

# ------------------------------------------- maintenance planning (DEMO)
# Illustrative thresholds ONLY. They are demo assumptions, not validated
# engineering recommendations.
DEMO_PRIORITY_THRESHOLD = 30   # predicted RUL below this  -> "Prioritize review"
DEMO_INSPECT_THRESHOLD = 80    # predicted RUL below this  -> "Plan inspection"
