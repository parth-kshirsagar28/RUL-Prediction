"""Metrics, plots and the generated report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402

from . import config  # noqa: E402


def regression_metrics(y_true, y_pred) -> dict:
    """R², RMSE and MAE (RMSE and MAE are in operating cycles)."""
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


# ------------------------------------------------------------------ plots
def plot_sensor_trends(df, sensors, units, path):
    """Selected sensor values against cycle for a few engines."""
    fig, axes = plt.subplots(len(sensors), 1, figsize=(9, 2.2 * len(sensors)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, sensor in zip(axes, sensors):
        for unit in units:
            engine = df[df[config.ID_COLUMN] == unit]
            ax.plot(engine[config.CYCLE_COLUMN], engine[sensor], label=f"Engine {unit}")
        ax.set_ylabel(sensor)
    axes[0].legend(loc="upper right", ncol=len(units), fontsize=8)
    axes[-1].set_xlabel("Operating cycle")
    fig.suptitle("Sensor trends over operating cycles")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_actual_vs_predicted(y_true, y_pred, title, path):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_true, y_pred, s=8, alpha=0.4)
    lim = [0, max(float(np.max(y_true)), float(np.max(y_pred))) * 1.05]
    ax.plot(lim, lim, "r--", label="Perfect prediction")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Actual RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_residuals(y_true, y_pred, title, path):
    residuals = np.asarray(y_pred) - np.asarray(y_true)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.histplot(residuals, bins=40, kde=True, ax=axes[0])
    axes[0].axvline(0, color="r", linestyle="--")
    axes[0].set_xlabel("Residual = predicted - actual (cycles)")
    axes[0].set_title("Residual distribution")
    axes[1].scatter(y_pred, residuals, s=8, alpha=0.4)
    axes[1].axhline(0, color="r", linestyle="--")
    axes[1].set_xlabel("Predicted RUL (cycles)")
    axes[1].set_ylabel("Residual (cycles)")
    axes[1].set_title("Residuals vs predicted")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------- report
def _markdown_table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(df.columns) + " |"
    divider = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, divider] + rows)


def _verdict(r2):
    return "met" if r2 > 0.70 else "NOT met"


def write_report(results: dict, comparison: pd.DataFrame, path) -> None:
    """Write a short report. Every number comes from the actual run."""
    val, test = results["validation"], results["test"]
    table = comparison.copy()
    for col in table.columns:
        if table[col].dtype.kind == "f":
            table[col] = table[col].round(3)
    text = f"""# RUL Prediction Report ({results['subset']})

> Research/educational demonstration on simulated NASA C-MAPSS data. Not a certified
> safety system; do not use for real maintenance decisions without validation on real
> equipment data.

## Methods
- **Data:** train/test/RUL files of subset {results['subset']}; {results['n_train_engines']} training
  engines were used for fitting and {results['n_val_engines']} held-out engines (split by engine ID,
  seed {results['seed']}) for validation.
- **Training target:** training RUL = engine's last cycle - row cycle. Capped target: min(RUL, {results['rul_cap']}).
- **Features:** operating settings + non-constant sensors (dropped constant sensors: {', '.join(results['constant_sensors']) or 'none'}).
  Feature sets compared: raw and rolling (trailing mean/std, window {results['rolling_window']}, per engine, no future data).
- **Preprocessing:** StandardScaler fitted on the training engines only.
- **Models compared:** mean baseline, Linear Regression, Random Forest and Gradient Boosting (two settings each).
- **Model selection:** lowest validation RMSE against the capped validation RUL; all predictions are clipped to
  [0, {results['rul_cap']}] so every candidate is scored on the same footing.
- **Test evaluation:** the last available row of each test engine is predicted and compared with `RUL_{results['subset']}.txt`.
  The test RUL values were not used for training or selection.

## Selected model
**{results['selected']['model']}** | features: {results['selected']['feature_set']} | training target: {results['selected']['target']}

## Results
### Validation (held-out training engines, all rows) - selected model
| Target used for scoring | R² | RMSE (cycles) | MAE (cycles) |
| --- | --- | --- | --- |
| Capped RUL (selection metric) | {val['capped']['r2']:.3f} | {val['capped']['rmse']:.2f} | {val['capped']['mae']:.2f} |
| Uncapped RUL | {val['uncapped']['r2']:.3f} | {val['uncapped']['rmse']:.2f} | {val['uncapped']['mae']:.2f} |

R² > 0.70 goal on validation (capped RUL): **{_verdict(val['capped']['r2'])}**.

### Test (last row of each test engine, {results['n_test_engines']} engines) - selected model
| Target used for scoring | R² | RMSE (cycles) | MAE (cycles) |
| --- | --- | --- | --- |
| Provided RUL file (uncapped) | {test['provided']['r2']:.3f} | {test['provided']['rmse']:.2f} | {test['provided']['mae']:.2f} |
| Provided RUL, capped at {results['rul_cap']} | {test['capped']['r2']:.3f} | {test['capped']['rmse']:.2f} | {test['capped']['mae']:.2f} |

R² > 0.70 goal on test (provided RUL): **{_verdict(test['provided']['r2'])}**.
Because predictions are limited to at most {results['rul_cap']} cycles, test engines whose true RUL is above
{results['rul_cap']} cannot be matched exactly; the capped row shows the score with that difference removed.

### All candidates (validation)
{_markdown_table(table)}

## Limitations
- Simulated data from one fault/operating condition (FD001); results may not transfer to real equipment.
- Validation uses 20% of the training engines only; scores vary with the engine split.
- A single last-row prediction per test engine is noisy; the RUL cap is a modelling choice.
- RUL is in operating cycles, not hours or days.

## Maintenance implications
Predicted RUL could help prioritise engines for inspection (higher RUL: keep monitoring; intermediate:
plan an inspection; low: prioritise review by qualified staff). The thresholds used in the dashboard
({config.DEMO_PRIORITY_THRESHOLD} and {config.DEMO_INSPECT_THRESHOLD} cycles) are demo assumptions; real thresholds must be validated against the
costs of missed failures and unnecessary maintenance. A predicted RUL is an estimate, not a countdown to failure.
"""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
