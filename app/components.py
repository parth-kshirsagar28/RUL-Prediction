"""Reusable pieces for the Streamlit dashboard."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

DEMO_NOTE = (
    "Maintenance categories below use demo thresholds only. They are illustrative "
    "assumptions, not validated engineering recommendations."
)


def metric_row(st, metrics: dict, title: str) -> None:
    """Show R², RMSE and MAE for one declared evaluation split."""
    st.markdown(f"**{title}**")
    col1, col2, col3 = st.columns(3)
    col1.metric("R²", f"{metrics['r2']:.3f}")
    col2.metric("RMSE (cycles)", f"{metrics['rmse']:.2f}")
    col3.metric("MAE (cycles)", f"{metrics['mae']:.2f}")


def sensor_figure(df: pd.DataFrame, unit: int, sensors: list):
    """Sensor values against operating cycle for one engine."""
    engine = df[df["unit"] == unit].sort_values("cycle")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for sensor in sensors:
        ax.plot(engine["cycle"], engine[sensor], label=sensor)
    ax.set_xlabel("Operating cycle")
    ax.set_ylabel("Sensor value")
    ax.set_title(f"Engine {unit}: sensor trends")
    if sensors:
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def band_counts(predictions: pd.DataFrame) -> pd.DataFrame:
    counts = predictions["maintenance_band"].value_counts().rename_axis("category")
    return counts.reset_index(name="engines")
