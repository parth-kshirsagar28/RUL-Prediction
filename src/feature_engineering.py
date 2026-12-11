"""Optional feature engineering (computed within each engine, by cycle order)."""
import pandas as pd

from . import config

FEATURE_SETS = ("raw", "rolling")


def add_rolling_features(df: pd.DataFrame, columns, window: int = config.ROLLING_WINDOW):
    """Trailing rolling mean/std per engine.

    Rows are ordered by (engine, cycle) and each window only looks at the
    current and PREVIOUS cycles of the same engine, so no future readings are
    used. The first rows use a shorter window (min_periods=1); a std over a
    single reading is set to 0.
    """
    df = df.sort_values([config.ID_COLUMN, config.CYCLE_COLUMN]).copy()
    grouped = df.groupby(config.ID_COLUMN)[list(columns)]
    roll_mean = grouped.rolling(window, min_periods=1).mean().reset_index(level=0, drop=True)
    roll_std = (
        grouped.rolling(window, min_periods=1).std().reset_index(level=0, drop=True).fillna(0.0)
    )
    roll_mean.columns = [f"{c}_roll_mean" for c in columns]
    roll_std.columns = [f"{c}_roll_std" for c in columns]
    return pd.concat([df, roll_mean, roll_std], axis=1)


def prepare_features(df: pd.DataFrame, feature_set: str, constant_sensors,
                     window: int = config.ROLLING_WINDOW):
    """Return (dataframe, feature_column_list) for the requested feature set.

    raw     : operating settings + non-constant sensors
    rolling : raw features + rolling mean/std of the non-constant sensors
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got '{feature_set}'.")
    sensors = [c for c in config.SENSOR_COLUMNS if c not in set(constant_sensors)]
    features = list(config.SETTING_COLUMNS) + sensors
    if feature_set == "rolling":
        df = add_rolling_features(df, sensors, window)
        features += [f"{c}_roll_mean" for c in sensors] + [f"{c}_roll_std" for c in sensors]
    else:
        df = df.sort_values([config.ID_COLUMN, config.CYCLE_COLUMN]).copy()
    return df.reset_index(drop=True), features
