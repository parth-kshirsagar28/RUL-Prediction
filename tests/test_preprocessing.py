import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.feature_engineering import add_rolling_features, prepare_features  # noqa: E402
from src.preprocessing import (  # noqa: E402
    build_model_pipeline,
    find_constant_sensors,
    split_by_engine,
)


def _synthetic(n_units=10, n_cycles=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        for c in range(1, n_cycles + 1):
            row = {"unit": u, "cycle": c}
            row.update({s: rng.normal() for s in config.SETTING_COLUMNS})
            row.update({s: rng.normal() + c * 0.1 for s in config.SENSOR_COLUMNS})
            rows.append(row)
    df = pd.DataFrame(rows)
    df["s_1"] = 518.67  # constant sensor
    return df


def test_split_is_by_engine_with_no_overlap():
    df = _synthetic()
    train, val = split_by_engine(df, 0.2, seed=1)
    assert set(train["unit"]).isdisjoint(set(val["unit"]))
    assert len(set(train["unit"]) | set(val["unit"])) == 10
    assert val["unit"].nunique() == 2
    # reproducible with the same seed
    _, val2 = split_by_engine(df, 0.2, seed=1)
    assert set(val["unit"]) == set(val2["unit"])


def test_constant_sensor_detection():
    df = _synthetic()
    assert find_constant_sensors(df) == ["s_1"]


def test_scaler_is_fit_on_training_data_only():
    from sklearn.linear_model import LinearRegression

    train = pd.DataFrame({"a": [0.0, 10.0]})
    pipe = build_model_pipeline(LinearRegression()).fit(train, [0.0, 1.0])
    scaler = pipe.named_steps["scaler"]
    assert scaler.mean_[0] == 5.0
    pipe.predict(pd.DataFrame({"a": [1000.0]}))  # applying to new data does not refit
    assert scaler.mean_[0] == 5.0


def test_rolling_features_use_only_past_data():
    df = _synthetic(n_units=2, n_cycles=10)
    base = add_rolling_features(df, ["s_2"], window=3)
    altered = df.copy()
    altered.loc[(altered["unit"] == 1) & (altered["cycle"] == 8), "s_2"] += 1000
    changed = add_rolling_features(altered, ["s_2"], window=3)
    early = (base["unit"] == 1) & (base["cycle"] < 8)
    assert np.allclose(base.loc[early, "s_2_roll_mean"], changed.loc[early, "s_2_roll_mean"])
    other = base["unit"] == 2  # other engines are never affected
    assert np.allclose(base.loc[other, "s_2_roll_mean"], changed.loc[other, "s_2_roll_mean"])


def test_prepare_features_drops_constant_sensor():
    df = _synthetic()
    _, raw = prepare_features(df, "raw", ["s_1"])
    assert "s_1" not in raw and len(raw) == 3 + 20
    _, rolling = prepare_features(df, "rolling", ["s_1"])
    assert len(rolling) == 3 + 20 + 40
