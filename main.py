# -*- coding: utf-8 -*-
#!/usr/bin/env python
"""
Dollar Forecast
===============
Descarga datos en línea del tipo de cambio, ajusta un modelo ARIMA
y proyecta los precios para toda la semana siguiente.

Uso:
    python main.py
    python main.py --ticker EURUSD=X --days 5
"""

import argparse
import sys
import io

# Forzar UTF-8 en la salida estándar (necesario en Windows con cp1252)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import config
from data_fetcher import fetch_exchange_rate
from forecaster   import fit_and_forecast
from visualizer   import plot_forecast


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pronóstico semanal del tipo de cambio usando ARIMA."
    )
    parser.add_argument(
        "--ticker", default=config.TICKER,
        help=f"Ticker de Yahoo Finance (default: {config.TICKER})",
    )
    parser.add_argument(
        "--years", type=int, default=config.HISTORY_YEARS,
        help=f"Años de historia a descargar (default: {config.HISTORY_YEARS})",
    )
    parser.add_argument(
        "--days", type=int, default=config.FORECAST_DAYS,
        help=f"Días hábiles a pronosticar (default: {config.FORECAST_DAYS})",
    )
    parser.add_argument(
        "--order", nargs=3, type=int, metavar=("P", "D", "Q"),
        default=None,
        help="Orden ARIMA explícito p d q (default: auto)",
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="No mostrar la figura (sólo guarda el CSV y la imagen)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    order = tuple(args.order) if args.order else config.ARIMA_ORDER

    # 1. Descargar datos
    try:
        series = fetch_exchange_rate(args.ticker, years=args.years)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    # 2. Ajustar modelo y generar pronóstico
    forecast_df = fit_and_forecast(series, forecast_days=args.days, order=order)

    # 3. Mostrar resultados en consola
    print("\n── Pronóstico para la próxima semana ──────────────────────")
    print(forecast_df.to_string(index=False, float_format="{:.4f}".format))
    print("──────────────────────────────────────────────────────────\n")

    # 4. Guardar CSV
    forecast_df.to_csv(config.OUTPUT_CSV, index=False)
    print(f"[output] CSV guardado en '{config.OUTPUT_CSV}'")

    # 5. Generar gráfico
    if not args.no_plot:
        plot_forecast(
            history=series,
            forecast_df=forecast_df,
            ticker=args.ticker,
            output_path=config.OUTPUT_FIGURE,
        )


if __name__ == "__main__":
    main()
