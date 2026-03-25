# -*- coding: utf-8 -*-
"""
Módulo de estrategia de compra/venta de divisas.

Dado el histórico y el pronóstico calcula:
- Tendencia del período pronosticado
- Mejor día para operar (comprar o vender)
- Ganancia/ahorro estimado respecto a operar hoy
- Señal de acción (ACTUAR HOY / ESPERAR / PRECAUCIÓN)
- Nivel de riesgo basado en el ancho del intervalo de confianza
"""

from dataclasses import dataclass
from typing import Literal
import numpy as np
import pandas as pd


Signal  = Literal["ACTUAR HOY", "ESPERAR", "PRECAUCION"]
Risk    = Literal["Bajo", "Moderado", "Alto"]
OpType  = Literal["compra", "venta"]


@dataclass
class StrategyResult:
    operation:        OpType
    trend_pct:        float          # % variación pronóstico primer→último día
    trend_label:      str            # "Alcista" / "Bajista" / "Lateral"
    best_day:         object         # date del mejor momento para operar
    best_price:       float          # precio pronosticado ese día
    current_price:    float          # último precio histórico
    price_diff_pct:   float          # (best - current) / current * 100
    signal:           Signal
    signal_reason:    str
    risk:             Risk
    risk_pct:         float          # ancho medio IC / precio (%)
    # Con monto
    amount_in:        float = 0.0   # monto ingresado por el usuario
    amount_out_today: float = 0.0   # resultado si opera hoy
    amount_out_best:  float = 0.0   # resultado si espera al mejor día
    extra:            float = 0.0   # diferencia (ganancia o ahorro)


def analyze(
    series: pd.Series,
    forecast_df: pd.DataFrame,
    operation: OpType,
    amount: float = 0.0,
) -> StrategyResult:
    """
    Analiza el pronóstico y genera recomendaciones de compra/venta.

    Parameters
    ----------
    series       : histórico de precios (índice DatetimeIndex).
    forecast_df  : DataFrame con columns date, forecast, lower_ci, upper_ci.
    operation    : 'compra' (gastar moneda base para obtener USD)
                   'venta'  (gastar USD para obtener moneda base)
    amount       : monto a operar (0 = solo señal, sin cálculo de P&L).
    """
    current_price = float(series.iloc[-1])
    fc     = forecast_df["forecast"].values
    lo     = forecast_df["lower_ci"].values
    hi     = forecast_df["upper_ci"].values
    dates  = forecast_df["date"].values

    # ── Tendencia ─────────────────────────────────────────────────────────
    trend_pct = (fc[-1] - fc[0]) / fc[0] * 100
    if abs(trend_pct) < 0.3:
        trend_label = "Lateral"
    elif trend_pct > 0:
        trend_label = "Alcista"
    else:
        trend_label = "Bajista"

    # ── Mejor día ─────────────────────────────────────────────────────────
    if operation == "compra":
        # Quiero pagar menos ARS por dólar → precio más bajo
        best_idx   = int(np.argmin(fc))
    else:
        # Quiero recibir más ARS por dólar → precio más alto
        best_idx   = int(np.argmax(fc))

    best_day   = dates[best_idx]
    best_price = float(fc[best_idx])
    price_diff_pct = (best_price - current_price) / current_price * 100

    # ── Señal ─────────────────────────────────────────────────────────────
    THRESHOLD = 0.5   # % mínimo de ventaja para recomendar esperar

    if operation == "compra":
        if best_price < current_price - current_price * THRESHOLD / 100:
            signal        = "ESPERAR"
            signal_reason = (f"El precio bajara {abs(price_diff_pct):.2f}% "
                             f"el {best_day}. Conviene esperar.")
        elif best_price > current_price * (1 + THRESHOLD / 100):
            signal        = "ACTUAR HOY"
            signal_reason = (f"El precio subira {price_diff_pct:.2f}% "
                             f"a lo largo de la semana. Conviene comprar hoy.")
        else:
            signal        = "PRECAUCION"
            signal_reason = "El precio se mantendra relativamente estable. Diferencia < 0.5%."
    else:  # venta
        if best_price > current_price * (1 + THRESHOLD / 100):
            signal        = "ESPERAR"
            signal_reason = (f"El precio subira {price_diff_pct:.2f}% "
                             f"el {best_day}. Conviene esperar para vender.")
        elif best_price < current_price - current_price * THRESHOLD / 100:
            signal        = "ACTUAR HOY"
            signal_reason = (f"El precio bajara {abs(price_diff_pct):.2f}% "
                             f"a lo largo de la semana. Conviene vender hoy.")
        else:
            signal        = "PRECAUCION"
            signal_reason = "El precio se mantendra relativamente estable. Diferencia < 0.5%."

    # ── Riesgo (ancho medio del IC relativo al precio) ────────────────────
    ic_widths  = (hi - lo) / fc * 100
    risk_pct   = float(ic_widths.mean())
    if risk_pct < 2:
        risk = "Bajo"
    elif risk_pct < 5:
        risk = "Moderado"
    else:
        risk = "Alto"

    # ── P&L estimado ──────────────────────────────────────────────────────
    amount_out_today = amount_out_best = extra = 0.0
    if amount > 0:
        if operation == "compra":
            # amount = ARS a gastar → obtengo USD
            amount_out_today = amount / current_price
            amount_out_best  = amount / best_price
            extra            = amount_out_best - amount_out_today   # USD extra
        else:
            # amount = USD a vender → obtengo ARS
            amount_out_today = amount * current_price
            amount_out_best  = amount * best_price
            extra            = amount_out_best - amount_out_today   # ARS extra

    return StrategyResult(
        operation        = operation,
        trend_pct        = trend_pct,
        trend_label      = trend_label,
        best_day         = best_day,
        best_price       = best_price,
        current_price    = current_price,
        price_diff_pct   = price_diff_pct,
        signal           = signal,
        signal_reason    = signal_reason,
        risk             = risk,
        risk_pct         = risk_pct,
        amount_in        = amount,
        amount_out_today = amount_out_today,
        amount_out_best  = amount_out_best,
        extra            = extra,
    )
