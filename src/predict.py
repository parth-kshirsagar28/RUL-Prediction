"""Inference helpers: load the saved model bundle and predict RUL per engine."""
import argparse

import joblib
import numpy as np
import pandas as pd

from . import config, data_loader
from .feature_engineering import prepare_features
from .preprocessing import last_row_per_engine


def load_bundle(path=None) -> dict:
    path = path or config.MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(f"No trained model at '{path}'. Run `python -m src.train` first.")
    return joblib.load(path)


def predict_rul(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Predict RUL for every row of ``df`` (raw C-MAPSS columns).

    Rolling features (if the model uses them) are computed within each engine
    using only current and previous cycles. Predictions are clipped to
    [0, output cap].
    """
    frame, features = prepare_features(
        df, bundle["feature_set"], bundle["constant_sensors"], bundle["rolling_window"]
    )
    if features != bundle["features"]:
        raise ValueError("Feature list does not match the saved model's feature list.")
    raw = bundle["pipeline"].predict(frame[features])
    frame = frame.copy()
    frame["predicted_rul"] = np.clip(raw, 0, bundle["output_cap"])
    return frame


def predict_last_rows(test_df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """One prediction per engine, from its last available row."""
    last = last_row_per_engine(predict_rul(test_df, bundle))
    return last[[config.ID_COLUMN, config.CYCLE_COLUMN, "predicted_rul"]].rename(
        columns={config.CYCLE_COLUMN: "last_cycle"}
    )


def maintenance_band(predicted_rul: float) -> str:
    """ILLUSTRATIVE planning category (demo thresholds, not engineering advice)."""
    if predicted_rul < config.DEMO_PRIORITY_THRESHOLD:
        return "Prioritize review"
    if predicted_rul < config.DEMO_INSPECT_THRESHOLD:
        return "Plan inspection"
    return "Continue monitoring"


def predict_test_engines(subset=None, data_dir=None, bundle=None, with_truth=True) -> pd.DataFrame:
    """Per-engine test predictions aligned with the rows of RUL_<subset>.txt."""
    bundle = bundle or load_bundle()
    test_df = data_loader.load_test(subset, data_dir)
    preds = predict_last_rows(test_df, bundle)
    if with_truth:
        rul = data_loader.load_rul(subset, data_dir).rename(columns={"rul": "true_rul"})
        if list(preds[config.ID_COLUMN]) != list(rul[config.ID_COLUMN]):
            raise ValueError("Test engine IDs do not align with the RUL file rows.")
        preds = preds.merge(rul, on=config.ID_COLUMN, how="left")
    preds["maintenance_band"] = preds["predicted_rul"].map(maintenance_band)
    return preds


def main():
    parser = argparse.ArgumentParser(description="Predict RUL for the test engines.")
    parser.add_argument("--subset", default=config.SUBSET)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output", default=str(config.TEST_PREDICTIONS_PATH))
    args = parser.parse_args()
    preds = predict_test_engines(args.subset, args.data_dir)
    preds.to_csv(args.output, index=False)
    print(preds.head(10).to_string(index=False))
    print(f"\nSaved {len(preds)} predictions to {args.output}")


if __name__ == "__main__":
    main()
