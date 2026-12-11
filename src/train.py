"""Train and compare models, then evaluate the selected one on the test set.

Run from the project root:   python -m src.train
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from . import config, data_loader, evaluate
from .feature_engineering import FEATURE_SETS, prepare_features
from .predict import maintenance_band
from .preprocessing import (
    add_rul_labels,
    add_test_rul_labels,
    build_model_pipeline,
    find_constant_sensors,
    last_row_per_engine,
    sensor_summary,
    split_by_engine,
)

TARGETS = {"capped": "rul_capped", "uncapped": "rul"}


def candidate_models(seed: int) -> dict:
    """Small, explainable comparison: a baseline, a linear model, and two
    settings each for Random Forest and Gradient Boosting."""
    return {
        "Mean baseline": lambda: DummyRegressor(strategy="mean"),
        "Linear Regression": lambda: LinearRegression(),
        "Random Forest (depth=10)": lambda: RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_leaf=5, n_jobs=-1, random_state=seed),
        "Random Forest (depth=None)": lambda: RandomForestRegressor(
            n_estimators=200, max_depth=None, min_samples_leaf=5, n_jobs=-1, random_state=seed),
        "Gradient Boosting (lr=0.1, depth=3)": lambda: GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.1, max_depth=3, random_state=seed),
        "Gradient Boosting (lr=0.05, depth=4)": lambda: GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4, random_state=seed),
    }


def run(subset=None, data_dir=None, seed=config.SEED, verbose=True) -> dict:
    subset = subset or config.SUBSET
    log = print if verbose else (lambda *a, **k: None)
    for folder in (config.DATA_PROCESSED_DIR, config.MODELS_DIR, config.FIGURES_DIR,
                   config.RESULTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    # 1-2. Load and inspect
    train_raw = data_loader.load_train(subset, data_dir)
    test_raw = data_loader.load_test(subset, data_dir)
    rul_df = data_loader.load_rul(subset, data_dir)
    log("Train summary:", data_loader.summarize(train_raw))
    log("Test summary: ", data_loader.summarize(test_raw))

    # 4. Labels
    train_labeled = add_rul_labels(train_raw, config.RUL_CAP)
    train_labeled.to_csv(config.DATA_PROCESSED_DIR / f"train_{subset}_labeled.csv", index=False)

    # 6. Engine-level split (before any fitting or sensor decisions)
    train_part, val_part = split_by_engine(train_labeled, config.VAL_FRACTION, seed)
    log(f"Engines: {train_part['unit'].nunique()} train / {val_part['unit'].nunique()} validation")

    # 5. Sensor inspection using the training engines only
    sensor_summary(train_part).to_csv(config.SENSOR_SUMMARY_PATH)
    constant_sensors = find_constant_sensors(train_part)
    log("Constant sensors removed:", constant_sensors)

    # 7-9. Train and compare on the same validation split
    rows, best = [], None
    for feature_set in FEATURE_SETS:
        tr, features = prepare_features(train_part, feature_set, constant_sensors,
                                        config.ROLLING_WINDOW)
        va, _ = prepare_features(val_part, feature_set, constant_sensors, config.ROLLING_WINDOW)
        for target_name, target_col in TARGETS.items():
            for model_name, make_model in candidate_models(seed).items():
                pipe = build_model_pipeline(make_model())
                pipe.fit(tr[features], tr[target_col])  # scaler fitted on training engines only
                pred = np.clip(pipe.predict(va[features]), 0, config.RUL_CAP)
                m_cap = evaluate.regression_metrics(va["rul_capped"], pred)
                m_unc = evaluate.regression_metrics(va["rul"], pred)
                rows.append({
                    "model": model_name, "features": feature_set, "target": target_name,
                    "val_r2": m_cap["r2"], "val_rmse": m_cap["rmse"], "val_mae": m_cap["mae"],
                    "val_r2_uncapped": m_unc["r2"], "val_rmse_uncapped": m_unc["rmse"],
                    "val_mae_uncapped": m_unc["mae"],
                })
                log(f"  {feature_set:8s} {target_name:9s} {model_name:38s} "
                    f"val RMSE={m_cap['rmse']:.2f} R2={m_cap['r2']:.3f}")
                if best is None or m_cap["rmse"] < best["rmse"]:
                    best = {"rmse": m_cap["rmse"], "pipeline": pipe, "features": features,
                            "feature_set": feature_set, "target": target_name,
                            "model": model_name, "val_pred": pred, "val_frame": va}

    comparison = pd.DataFrame(rows).sort_values("val_rmse").reset_index(drop=True)
    comparison.to_csv(config.COMPARISON_PATH, index=False)
    log(f"\nSelected (lowest validation RMSE): {best['model']} | {best['feature_set']} | "
        f"{best['target']}")

    # Save model + preprocessing pipeline + feature list together
    bundle = {
        "pipeline": best["pipeline"], "features": best["features"],
        "feature_set": best["feature_set"], "model_name": best["model"],
        "target": best["target"], "target_column": TARGETS[best["target"]],
        "rul_cap": config.RUL_CAP, "output_cap": config.RUL_CAP,
        "rolling_window": config.ROLLING_WINDOW, "constant_sensors": constant_sensors,
        "seed": seed, "subset": subset,
    }
    joblib.dump(bundle, config.MODEL_PATH)

    # Selected model on validation (held-out training engines)
    va = best["val_frame"]
    val_metrics = {
        "capped": evaluate.regression_metrics(va["rul_capped"], best["val_pred"]),
        "uncapped": evaluate.regression_metrics(va["rul"], best["val_pred"]),
    }

    # 11. Test-set inference: last available row of each test engine
    test_feat, features = prepare_features(test_raw, best["feature_set"], constant_sensors,
                                           config.ROLLING_WINDOW)
    test_last = last_row_per_engine(test_feat)
    test_pred = np.clip(best["pipeline"].predict(test_last[features]), 0, config.RUL_CAP)
    truth = rul_df.set_index("unit").loc[test_last["unit"], "rul"].to_numpy()
    test_metrics = {
        "provided": evaluate.regression_metrics(truth, test_pred),
        "capped": evaluate.regression_metrics(np.minimum(truth, config.RUL_CAP), test_pred),
    }
    test_table = pd.DataFrame({
        "unit": test_last["unit"].to_numpy(), "last_cycle": test_last["cycle"].to_numpy(),
        "predicted_rul": test_pred, "true_rul": truth,
    })
    test_table["maintenance_band"] = test_table["predicted_rul"].map(maintenance_band)
    test_table.to_csv(config.TEST_PREDICTIONS_PATH, index=False)

    # 10. Plots
    shown = [c for c in config.SENSOR_COLUMNS if c not in constant_sensors][:6]
    evaluate.plot_sensor_trends(train_labeled, shown, sorted(train_labeled["unit"].unique())[:3],
                                config.FIGURES_DIR / "sensor_trends.png")
    evaluate.plot_actual_vs_predicted(
        va["rul_capped"], best["val_pred"], "Validation: actual vs predicted RUL (capped actual)",
        config.FIGURES_DIR / "val_actual_vs_predicted.png")
    evaluate.plot_residuals(va["rul_capped"], best["val_pred"], "Validation residuals",
                            config.FIGURES_DIR / "val_residuals.png")
    evaluate.plot_actual_vs_predicted(
        truth, test_pred, "Test (last row per engine): actual vs predicted RUL",
        config.FIGURES_DIR / "test_actual_vs_predicted.png")
    evaluate.plot_residuals(truth, test_pred, "Test residuals (last row per engine)",
                            config.FIGURES_DIR / "test_residuals.png")

    # Processed feature data for the selected feature set
    train_feat, _ = prepare_features(train_labeled, best["feature_set"], constant_sensors,
                                     config.ROLLING_WINDOW)
    train_feat.to_csv(config.DATA_PROCESSED_DIR / f"train_{subset}_features.csv", index=False)

    results = {
        "subset": subset, "seed": seed, "rul_cap": config.RUL_CAP,
        "rolling_window": config.ROLLING_WINDOW, "val_fraction": config.VAL_FRACTION,
        "n_train_engines": int(train_part["unit"].nunique()),
        "n_val_engines": int(val_part["unit"].nunique()),
        "n_test_engines": int(len(test_table)),
        "constant_sensors": constant_sensors, "features": features,
        "target_definition": (
            "RUL = last training cycle - current cycle; capped target = min(RUL, "
            f"{config.RUL_CAP}). Predictions are clipped to [0, {config.RUL_CAP}]. "
            "Validation selection metric uses the capped validation RUL; uncapped scores are "
            "reported alongside. Test metrics use the provided RUL file (uncapped) and, "
            "separately, the provided RUL capped at the same value."),
        "selected": {"model": best["model"], "feature_set": best["feature_set"],
                     "target": best["target"]},
        "validation": val_metrics, "test": test_metrics,
    }
    with open(config.METRICS_PATH, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    report_cols = ["model", "features", "target", "val_r2", "val_rmse", "val_mae"]
    evaluate.write_report(results, comparison[report_cols], config.REPORT_PATH)

    log("\nValidation (selected model):", val_metrics)
    log("Test (selected model):      ", test_metrics)
    return results


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate RUL models.")
    parser.add_argument("--subset", default=config.SUBSET)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()
    run(args.subset, args.data_dir, args.seed)


if __name__ == "__main__":
    main()
