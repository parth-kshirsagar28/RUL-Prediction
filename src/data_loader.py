"""Load the NASA C-MAPSS text files (whitespace-delimited, 26 columns)."""
from pathlib import Path

import pandas as pd

from . import config


def _resolve_dir(data_dir=None) -> Path:
    return Path(data_dir) if data_dir is not None else config.DATA_RAW_DIR


def _check_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find '{path.name}' in '{path.parent}'. Copy the downloaded NASA "
            "C-MAPSS files into data/raw/NASA_CMAPSS/ or set the CMAPSS_DATA_DIR "
            "environment variable to the folder that contains them."
        )


def read_cmapss_file(path) -> pd.DataFrame:
    """Read one train_/test_ file with a whitespace-aware parser.

    Trailing whitespace creates empty extra columns in these files, so empty
    columns are dropped and the 26-column layout is verified.
    """
    path = Path(path)
    _check_exists(path)
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != len(config.COLUMN_NAMES):
        raise ValueError(
            f"{path.name}: expected {len(config.COLUMN_NAMES)} columns, found {df.shape[1]}."
        )
    df.columns = config.COLUMN_NAMES
    df[config.ID_COLUMN] = df[config.ID_COLUMN].astype(int)
    df[config.CYCLE_COLUMN] = df[config.CYCLE_COLUMN].astype(int)
    return df


def load_train(subset=None, data_dir=None) -> pd.DataFrame:
    subset = subset or config.SUBSET
    return read_cmapss_file(_resolve_dir(data_dir) / f"train_{subset}.txt")


def load_test(subset=None, data_dir=None) -> pd.DataFrame:
    subset = subset or config.SUBSET
    return read_cmapss_file(_resolve_dir(data_dir) / f"test_{subset}.txt")


def load_rul(subset=None, data_dir=None) -> pd.DataFrame:
    """Ground-truth RUL file: one value per test engine, in test-engine order.

    Returns a DataFrame with columns ``unit`` (1..N, matching the engine IDs
    in the test file by row order) and ``rul``.
    """
    subset = subset or config.SUBSET
    path = _resolve_dir(data_dir) / f"RUL_{subset}.txt"
    _check_exists(path)
    rul = pd.read_csv(path, sep=r"\s+", header=None)
    rul = rul.dropna(axis=1, how="all")
    if rul.shape[1] != 1:
        raise ValueError(f"{path.name}: expected 1 column, found {rul.shape[1]}.")
    rul.columns = ["rul"]
    rul.insert(0, config.ID_COLUMN, range(1, len(rul) + 1))
    return rul


def summarize(df: pd.DataFrame) -> dict:
    """Row/column/engine counts, cycle ranges and missing values."""
    cycles_per_engine = df.groupby(config.ID_COLUMN)[config.CYCLE_COLUMN].max()
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "engines": int(df[config.ID_COLUMN].nunique()),
        "min_cycle": int(df[config.CYCLE_COLUMN].min()),
        "max_cycle": int(df[config.CYCLE_COLUMN].max()),
        "min_engine_length": int(cycles_per_engine.min()),
        "max_engine_length": int(cycles_per_engine.max()),
        "mean_engine_length": float(cycles_per_engine.mean()),
        "missing_values": int(df.isna().sum().sum()),
    }
