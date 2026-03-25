"""Genera gráficos del histórico y del pronóstico."""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def plot_forecast(
    history: pd.Series,
    forecast_df: pd.DataFrame,
    ticker: str,
    output_path: str = "forecast.png",
    tail_days: int = 90,
) -> None:
    """
    Dibuja los últimos `tail_days` días de historia más el pronóstico
    con banda de confianza al 95 %.

    Parameters
    ----------
    history      : serie histórica completa.
    forecast_df  : DataFrame con columnas date, forecast, lower_ci, upper_ci.
    ticker       : nombre del par de divisas (para el título).
    output_path  : ruta donde guardar la imagen.
    tail_days    : cantidad de días históricos a mostrar.
    """
    recent = history.iloc[-tail_days:]

    fig, ax = plt.subplots(figsize=(12, 5))

    # ── Historia ──
    ax.plot(recent.index, recent.values,
            color="#2c7be5", linewidth=1.8, label="Histórico")

    # ── Pronóstico ──
    fc_dates = pd.to_datetime(forecast_df["date"])
    ax.plot(fc_dates, forecast_df["forecast"],
            color="#e74c3c", linewidth=2.0, linestyle="--",
            marker="o", markersize=5, label="Pronóstico")

    # Banda de confianza 95 %
    ax.fill_between(
        fc_dates,
        forecast_df["lower_ci"],
        forecast_df["upper_ci"],
        color="#e74c3c", alpha=0.15, label="IC 95 %",
    )

    # Línea vertical que separa historia de pronóstico
    ax.axvline(recent.index[-1], color="gray", linewidth=0.8, linestyle=":")

    # Anotaciones de los valores pronosticados
    for _, row in forecast_df.iterrows():
        ax.annotate(
            f"{row['forecast']:.2f}",
            xy=(pd.Timestamp(row["date"]), row["forecast"]),
            xytext=(0, 8), textcoords="offset points",
            fontsize=7.5, ha="center", color="#c0392b",
        )

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    fig.autofmt_xdate()

    ax.set_title(f"Pronóstico semanal · {ticker}", fontsize=14, fontweight="bold")
    ax.set_ylabel("Precio de cierre")
    ax.set_xlabel("Fecha")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"[plot] Figura guardada en '{output_path}'")
    plt.show()
