"""Streamlit dashboard for the RUL project.

Run from the project root:   streamlit run app/streamlit_app.py
Requires `python -m src.train` to have been run first.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from components import DEMO_NOTE, band_counts, metric_row, sensor_figure  # noqa: E402
from src import config, data_loader  # noqa: E402
from src.predict import maintenance_band  # noqa: E402

st.set_page_config(page_title="RUL Prediction - NASA C-MAPSS", layout="wide")


@st.cache_data
def load_results():
    with open(config.METRICS_PATH, encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data
def load_predictions():
    return pd.read_csv(config.TEST_PREDICTIONS_PATH)


@st.cache_data
def load_test_data(subset):
    return data_loader.load_test(subset)


if not (config.METRICS_PATH.exists() and config.TEST_PREDICTIONS_PATH.exists()):
    st.error("No results found. Run `python -m src.train` from the project root first.")
    st.stop()

results = load_results()
predictions = load_predictions()
test_df = load_test_data(results["subset"])

# 1. Project overview
st.title("Predictive Maintenance: Remaining Useful Life (RUL)")
st.markdown(
    f"""
Predicts how many **operating cycles** an engine can keep running before its end-of-life point
in the NASA C-MAPSS turbofan simulation data (subset **{results['subset']}**).

**Chosen model:** {results['selected']['model']} | features: {results['selected']['feature_set']} |
training target: {results['selected']['target']} RUL (cap {results['rul_cap']})

*Research/educational demonstration on simulated data. Not a certified safety system, and it does
not identify which component may fail.*
"""
)

# 2. Model performance
st.header("Model performance")
left, right = st.columns(2)
with left:
    metric_row(st, results["validation"]["capped"],
               f"Validation ({results['n_val_engines']} held-out training engines, capped RUL)")
with right:
    metric_row(st, results["test"]["provided"],
               f"Test ({results['n_test_engines']} engines, last row, provided RUL)")
st.caption(results["target_definition"])

# 3. Engine selector
st.header("Engine RUL prediction")
unit = st.selectbox("Engine ID", predictions["unit"].tolist())
row = predictions[predictions["unit"] == unit].iloc[0]
c1, c2, c3 = st.columns(3)
c1.metric("Last observed cycle", int(row["last_cycle"]))
c2.metric("Predicted RUL (cycles)", f"{row['predicted_rul']:.1f}")
c3.metric("True RUL (cycles)", f"{row['true_rul']:.0f}")
st.info(f"Illustrative category: **{maintenance_band(row['predicted_rul'])}**. {DEMO_NOTE}")

# 4. Sensor trends
st.header("Sensor trends")
sensors = [c for c in config.SENSOR_COLUMNS if c not in results["constant_sensors"]]
chosen = st.multiselect("Sensors", sensors, default=sensors[:3])
st.pyplot(sensor_figure(test_df, unit, chosen))

# 5. Prediction table
st.header("Prediction table")
st.dataframe(
    predictions[["unit", "last_cycle", "predicted_rul", "true_rul", "maintenance_band"]]
    .rename(columns={"unit": "Engine ID", "last_cycle": "Last observed cycle",
                     "predicted_rul": "Predicted RUL", "true_rul": "True RUL",
                     "maintenance_band": "Illustrative category"}),
    width="stretch",
)

# 6. Maintenance planning illustration
st.header("Maintenance planning illustration")
st.warning(
    f"{DEMO_NOTE} Demo thresholds: below {config.DEMO_PRIORITY_THRESHOLD} cycles = prioritize "
    f"review; below {config.DEMO_INSPECT_THRESHOLD} = plan inspection; otherwise continue monitoring."
)
st.bar_chart(band_counts(predictions).set_index("category"))
