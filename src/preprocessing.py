"""Labels, sensor inspection, engine-level splitting and scaling pipelines."""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config


# ------------------------------------------------------------------ labels
def add_rul_labels(train_df: pd.DataFrame, cap: int = config.RUL_CAP) -> pd.DataFrame:
    """Add training RUL targets.

    ``rul``        = (engine's last training cycle) - (row's cycle)
    ``rul_capped`` = min(rul, cap)
    """
    df = train_df.copy()
    max_cycle = df.groupby(config.ID_COLUMN)[config.CYCLE_COLUMN].transform("max")
    df["rul"] = max_cycle - df[config.CYCLE_COLUMN]
    df["rul_capped"] = df["rul"].clip(upper=cap)
    return df


def last_row_per_engine(df: pd.DataFrame) -> pd.DataFrame:
    """Last available (highest-cycle) row of every engine, ordered by engine ID."""
    df = df.sort_values([config.ID_COLUMN, config.CYCLE_COLUMN])
    return df.groupby(config.ID_COLUMN, as_index=False).tail(1).reset_index(drop=True)


def add_test_rul_labels(
    test_df: pd.DataFrame, rul_df: pd.DataFrame, cap: int = config.RUL_CAP
) -> pd.DataFrame:
    """Label every test row using the provided end-of-trajectory RUL values.

    Test engines are censored before failure, so the implied failure cycle is
    ``max test cycle + provided RUL`` (NOT the last observed test cycle).
    """
    df = test_df.copy()
    max_cycle = df.groupby(config.ID_COLUMN)[config.CYCLE_COLUMN].max()
    provided = rul_df.set_index(config.ID_COLUMN)["rul"]
    engines = sorted(df[config.ID_COLUMN].unique())
    if len(engines) != len(provided) or list(engines) != list(provided.index):
        raise ValueError(
            "Test engine IDs do not line up with the rows of the RUL file "
            f"({len(engines)} engines vs {len(provided)} RUL values)."
        )
    final_cycle = (max_cycle + provided).rename("final_cycle")
    df = df.merge(final_cycle, left_on=config.ID_COLUMN, right_index=True, how="left")
    df["rul"] = df["final_cycle"] - df[config.CYCLE_COLUMN]
    df["rul_capped"] = df["rul"].clip(upper=cap)
    return df.drop(columns="final_cycle")


# ---------------------------------------------------------- sensor review
def sensor_summary(train_df: pd.DataFrame) -> pd.DataFrame:
    """Per-column statistics used to decide which constant sensors to drop."""
    cols = config.SETTING_COLUMNS + config.SENSOR_COLUMNS
    summary = train_df[cols].agg(["mean", "std", "min", "max", "nunique"]).T
    summary["is_constant"] = (summary["nunique"] <= 1) | (
        summary["std"].fillna(0.0) <= config.CONSTANT_STD_TOLERANCE
    )
    summary.index.name = "column"
    return summary


def find_constant_sensors(train_df: pd.DataFrame) -> list:
    """Sensor columns that are constant in the training data (settings are kept)."""
    summary = sensor_summary(train_df)
    flagged = summary.index[summary["is_constant"]]
    return [c for c in config.SENSOR_COLUMNS if c in set(flagged)]


# --------------------------------------------------------------- splitting
def split_by_engine(df: pd.DataFrame, val_fraction: float = config.VAL_FRACTION,
                    seed: int = config.SEED):
    """Engine-level split: every row of an engine lands on the same side."""
    units = np.sort(df[config.ID_COLUMN].unique())
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(units)
    n_val = max(1, int(round(len(units) * val_fraction)))
    val_units = set(shuffled[:n_val].tolist())
    is_val = df[config.ID_COLUMN].isin(val_units)
    return df[~is_val].copy(), df[is_val].copy()


# ----------------------------------------------------------- scaling model
def build_model_pipeline(model) -> Pipeline:
    """Scaler + regressor. Fitting the pipeline fits the scaler on the training
    portion only; the same fitted scaler is then applied to validation/test."""
    return Pipeline([("scaler", StandardScaler()), ("model", model)])
