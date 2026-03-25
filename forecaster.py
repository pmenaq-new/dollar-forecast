# -*- coding: utf-8 -*-
"""
Modulo de pronostico - multiples metodos de series temporales.

Metodos disponibles
-------------------
  arima       : ARIMA con seleccion automatica por AIC
  arima_trend : ARIMA + tendencia determinista (trend='ct') para capturar deriva mensual/anual
  sarima      : SARIMA con estacionalidad semanal (5 dias habiles)
  stl_arima   : Descomposicion STL + ARIMA en residuos (mejor captura tendencia larga)
  ets         : Suavizamiento Exponencial con tendencia amortiguada (Holt-Winters)
  linear      : Regresion lineal sobre los ultimos 90 dias
  sma         : Media Movil Simple con deriva (SMA-20)
  prophet     : Prophet de Meta (requiere: pip install prophet)
  xgboost     : XGBoost con lag features  (requiere: pip install xgboost)
  lstm        : Red LSTM via Keras          (requiere: pip install tensorflow)
"""

import warnings
import itertools
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import STL

warnings.filterwarnings("ignore")

# Metodos disponibles: clave interna -> etiqueta UI
METHODS = {
    "ensemble":    "Ensamblaje (todos los modelos)",
    "arima":       "ARIMA (auto-AIC)",
    "arima_trend": "ARIMA + Tendencia (drift)",
    "sarima":      "SARIMA (estacionalidad semanal)",
    "stl_arima":   "STL-ARIMA (tendencia larga)",
    "ets":         "Suaviz. Exponencial (ETS)",
    "linear":      "Tendencia Lineal",
    "sma":         "Media Movil (SMA-20)",
    "prophet":     "Prophet (Meta)  [pip install prophet]",
    "xgboost":     "XGBoost (lag features)  [pip install xgboost]",
    "lstm":        "LSTM (Red Neuronal)  [pip install tensorflow]",
}


# ── Utilidades comunes ─────────────────────────────────────────────────────

def _future_bdays(series: pd.Series, steps: int) -> pd.DatetimeIndex:
    return pd.bdate_range(
        start=series.index[-1] + pd.Timedelta(days=1),
        periods=steps,
    )

def _make_df(dates, mean, lower, upper) -> pd.DataFrame:
    return pd.DataFrame({
        "date":     pd.to_datetime(dates).date,
        "forecast": np.asarray(mean, dtype=float),
        "lower_ci": np.asarray(lower, dtype=float),
        "upper_ci": np.asarray(upper, dtype=float),
    })


# ── ARIMA ──────────────────────────────────────────────────────────────────

def _adf_order(series: pd.Series, max_d: int = 2) -> int:
    for d in range(max_d + 1):
        s = series.diff(d).dropna() if d > 0 else series
        if adfuller(s, autolag="AIC")[1] < 0.05:
            return d
    return max_d

def _auto_arima(series: pd.Series) -> Tuple[int, int, int]:
    d = _adf_order(series)
    best_aic, best_order = np.inf, (1, d, 1)
    for p, q in itertools.product(range(5), range(5)):
        try:
            r = SARIMAX(series, order=(p, d, q),
                        enforce_stationarity=False,
                        enforce_invertibility=False).fit(disp=False)
            if r.aic < best_aic:
                best_aic, best_order = r.aic, (p, d, q)
        except Exception:
            continue
    return best_order

def _forecast_arima(series, steps, order=None):
    if order is None:
        order = _auto_arima(series)
    res  = SARIMAX(series, order=order,
                   enforce_stationarity=False,
                   enforce_invertibility=False).fit(disp=False)
    pred = res.get_forecast(steps=steps)
    ci   = pred.conf_int(alpha=0.05)
    return (pred.predicted_mean.values,
            ci.iloc[:, 0].values,
            ci.iloc[:, 1].values,
            f"ARIMA{order}  AIC={res.aic:.0f}")


# ── ARIMA + Tendencia determinista ─────────────────────────────────────────

def _forecast_arima_trend(series, steps, order=None):
    """ARIMA con termino de tendencia lineal determinista (trend='ct').
    Captura la deriva mensual/anual que el ARIMA puro pierde al hacer
    diferenciacion.  Usa trend='ct' que incluye constante + tendencia lineal
    en el modelo en niveles (equivalente a ARIMA con drift cuando d>=1).
    """
    if order is None:
        order = _auto_arima(series)
    res  = SARIMAX(series, order=order, trend="ct",
                   enforce_stationarity=False,
                   enforce_invertibility=False).fit(disp=False)
    pred = res.get_forecast(steps=steps)
    ci   = pred.conf_int(alpha=0.05)
    return (pred.predicted_mean.values,
            ci.iloc[:, 0].values,
            ci.iloc[:, 1].values,
            f"ARIMA{order}+trend  AIC={res.aic:.0f}")


# ── SARIMA (estacionalidad semanal) ────────────────────────────────────────

def _forecast_sarima(series, steps):
    """SARIMA(1,1,1)(1,0,1)[5] - captura patron semanal de 5 dias habiles
    ademas de la tendencia de corto plazo.
    """
    d = _adf_order(series)
    # Busca mejores ordenes (p,q) con componente estacional fija (1,0,1)[5]
    best_aic, best_order = np.inf, (1, d, 1)
    for p, q in itertools.product(range(4), range(4)):
        try:
            r = SARIMAX(series,
                        order=(p, d, q),
                        seasonal_order=(1, 0, 1, 5),
                        enforce_stationarity=False,
                        enforce_invertibility=False).fit(disp=False)
            if r.aic < best_aic:
                best_aic, best_order = r.aic, (p, d, q)
        except Exception:
            continue
    p, d, q = best_order
    res  = SARIMAX(series,
                   order=(p, d, q),
                   seasonal_order=(1, 0, 1, 5),
                   trend="c",
                   enforce_stationarity=False,
                   enforce_invertibility=False).fit(disp=False)
    pred = res.get_forecast(steps=steps)
    ci   = pred.conf_int(alpha=0.05)
    return (pred.predicted_mean.values,
            ci.iloc[:, 0].values,
            ci.iloc[:, 1].values,
            f"SARIMA({p},{d},{q})(1,0,1)[5]  AIC={res.aic:.0f}")


# ── STL-ARIMA (tendencia larga) ────────────────────────────────────────────

def _forecast_stl_arima(series, steps):
    """Descomposicion STL + ARIMA en residuos.
    1. STL descompone: serie = tendencia + estacionalidad + residuo
    2. Se proyecta la tendencia con regresion lineal (ultimos 90 dias)
    3. La estacionalidad se repite ciclicamente
    4. Los residuos se modelan con ARIMA auto-AIC
    5. Pronostico final = tendencia_fut + estacionalidad_fut + residuo_fut
    Este metodo es el que mejor captura tendencias mensuales y anuales.
    """
    # STL requiere periodo; usamos 5 (semana laboral)
    period = 5
    # Necesitamos al menos 2 periodos completos
    if len(series) < 2 * period + 1:
        raise ValueError("Serie muy corta para STL-ARIMA (min 11 obs)")

    stl    = STL(series, period=period, robust=True)
    result = stl.fit()

    trend_comp    = result.trend
    seasonal_comp = result.seasonal
    resid_comp    = result.resid

    # ── Proyeccion de tendencia: regresion lineal sobre ultimos 90 dias ──
    window = min(90, len(trend_comp))
    t_tail = trend_comp.iloc[-window:]
    x      = np.arange(len(t_tail))
    coef   = np.polyfit(x, t_tail.values, 1)
    x_fut  = np.arange(len(t_tail), len(t_tail) + steps)
    trend_fut = np.polyval(coef, x_fut)

    # ── Proyeccion estacional: repetir el ultimo ciclo ──────────────────
    last_season = seasonal_comp.values[-period:]
    seasonal_fut = np.array([last_season[i % period] for i in range(steps)])

    # ── ARIMA en residuos ───────────────────────────────────────────────
    resid_series = pd.Series(resid_comp.values, index=series.index)
    resid_mean, resid_lo, resid_hi, _ = _forecast_arima(resid_series, steps)

    mean = trend_fut + seasonal_fut + resid_mean
    lo   = trend_fut + seasonal_fut + resid_lo
    hi   = trend_fut + seasonal_fut + resid_hi
    slope_label = f"{coef[0]:+.2f}/dia"
    return mean, lo, hi, f"STL-ARIMA  tendencia={slope_label}"


# ── ETS ────────────────────────────────────────────────────────────────────

def _forecast_ets(series, steps):
    model  = ExponentialSmoothing(series, trend="add", seasonal=None, damped_trend=True)
    result = model.fit(optimized=True)
    mean   = result.forecast(steps).values
    expand = 1.96 * result.resid.std() * np.sqrt(np.arange(1, steps + 1))
    label  = (f"ETS(A,Ad,N)  alpha={result.params['smoothing_level']:.3f}"
              f"  beta={result.params['smoothing_trend']:.3f}")
    return mean, mean - expand, mean + expand, label


# ── Tendencia Lineal ───────────────────────────────────────────────────────

def _forecast_linear(series, steps, window: int = 90):
    s      = series.iloc[-window:]
    x      = np.arange(len(s))
    coef   = np.polyfit(x, s.values, 1)
    x_fut  = np.arange(len(s), len(s) + steps)
    mean   = np.polyval(coef, x_fut)
    std    = (s.values - np.polyval(coef, x)).std()
    expand = 1.96 * std * np.sqrt(np.arange(1, steps + 1))
    return mean, mean - expand, mean + expand, f"Tendencia Lineal  pendiente={coef[0]:+.3f}/dia"


# ── SMA ────────────────────────────────────────────────────────────────────

def _forecast_sma(series, steps, window: int = 20):
    tail   = series.iloc[-window:]
    sma    = tail.mean()
    drift  = series.diff().dropna().iloc[-window:].mean()
    mean   = np.array([sma + drift * (i + 1) for i in range(steps)])
    expand = 1.96 * tail.std() * np.sqrt(np.arange(1, steps + 1))
    return mean, mean - expand, mean + expand, f"SMA({window})  drift={drift:+.2f}/dia"


# ── Prophet ────────────────────────────────────────────────────────────────

def _forecast_prophet(series, steps):
    try:
        import logging
        logging.getLogger("prophet").setLevel(logging.ERROR)
        logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
        from prophet import Prophet
    except ImportError:
        raise ImportError("Prophet no instalado. Ejecuta: pip install prophet")

    idx = series.index
    if hasattr(idx, "tz") and idx.tz is not None:
        idx = idx.tz_localize(None)

    df = pd.DataFrame({"ds": idx, "y": series.values.astype(float)})
    m  = Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
        interval_width=0.95,
        changepoint_prior_scale=0.05,
    )
    m.fit(df)
    future = m.make_future_dataframe(periods=steps, freq="B")
    fc     = m.predict(future).tail(steps)
    return (fc["yhat"].values,
            fc["yhat_lower"].values,
            fc["yhat_upper"].values,
            "Prophet (Meta)  weekly+yearly seasonality")


# ── XGBoost ────────────────────────────────────────────────────────────────

def _lag_matrix(values: np.ndarray, n_lags: int):
    """Construye (X, y) con lag features + rolling stats."""
    rows = []
    for i in range(n_lags, len(values)):
        lags     = values[i - n_lags : i][::-1]
        roll5    = values[max(0, i - 5) : i].mean()
        roll20   = values[max(0, i - 20): i].mean()
        roll_std = values[max(0, i - 10): i].std() + 1e-8
        rows.append(np.concatenate([lags, [roll5, roll20, roll_std, float(i)]]))
    X = np.array(rows)
    y = values[n_lags:]
    return X, y

def _step_feat(hist: list, pos: int, n_lags: int) -> np.ndarray:
    a     = np.array(hist)
    lags  = a[-n_lags:][::-1]
    r5    = a[-5:].mean()  if len(a) >= 5  else a.mean()
    r20   = a[-20:].mean() if len(a) >= 20 else a.mean()
    rstd  = a[-10:].std()  if len(a) >= 10 else a.std() + 1e-8
    return np.concatenate([lags, [r5, r20, rstd, float(pos)]]).reshape(1, -1)

def _forecast_xgboost(series, steps, n_lags: int = 20, n_est: int = 300):
    try:
        from xgboost import XGBRegressor
    except ImportError:
        raise ImportError("XGBoost no instalado. Ejecuta: pip install xgboost")

    values = series.values.astype(float)
    X, y   = _lag_matrix(values, n_lags)

    model = XGBRegressor(
        n_estimators=n_est, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=0,
    )
    model.fit(X, y)
    resid_std = float(np.std(y - model.predict(X)))

    hist = list(values)
    mean_preds = []
    for i in range(steps):
        feat = _step_feat(hist, len(hist), n_lags)
        pred = float(model.predict(feat)[0])
        mean_preds.append(pred)
        hist.append(pred)

    mean   = np.array(mean_preds)
    expand = 1.96 * resid_std * np.sqrt(np.arange(1, steps + 1))
    return mean, mean - expand, mean + expand, f"XGBoost (n_lags={n_lags}, n_est={n_est})"


# ── LSTM ───────────────────────────────────────────────────────────────────

def _forecast_lstm(series, steps, look_back: int = 30, epochs: int = 40, units: int = 64):
    try:
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.callbacks import EarlyStopping
    except ImportError:
        raise ImportError("TensorFlow no instalado. Ejecuta: pip install tensorflow")

    values = series.values.astype(float)
    mn, mx = values.min(), values.max()
    rng    = mx - mn + 1e-8
    norm   = (values - mn) / rng

    # Secuencias
    X_lst, y_lst = [], []
    for i in range(look_back, len(norm)):
        X_lst.append(norm[i - look_back : i])
        y_lst.append(norm[i])
    X_arr = np.array(X_lst).reshape(-1, look_back, 1)
    y_arr = np.array(y_lst)

    model = Sequential([
        LSTM(units, return_sequences=True, input_shape=(look_back, 1)),
        Dropout(0.2),
        LSTM(units // 2),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model.fit(X_arr, y_arr, epochs=epochs, batch_size=32,
              validation_split=0.1, verbose=0, callbacks=[es])

    resid_std = float(np.std(y_arr - model.predict(X_arr, verbose=0).ravel()))

    seq = list(norm[-look_back:])
    mean_norm = []
    for _ in range(steps):
        inp  = np.array(seq[-look_back:]).reshape(1, look_back, 1)
        pred = float(model.predict(inp, verbose=0)[0, 0])
        mean_norm.append(pred)
        seq.append(pred)

    mn_arr = np.array(mean_norm)
    expand = 1.96 * resid_std * np.sqrt(np.arange(1, steps + 1))

    mean = mn_arr * rng + mn
    lo   = (mn_arr - expand) * rng + mn
    hi   = (mn_arr + expand) * rng + mn
    return mean, lo, hi, f"LSTM ({units}/{units//2} units, look_back={look_back})"


# ── Ensamblaje ─────────────────────────────────────────────────────────────

def forecast_all(
    series: pd.Series,
    days: int,
    arima_order: Optional[Tuple[int, int, int]] = None,
) -> dict:
    """
    Ejecuta todos los metodos disponibles sobre la serie dada.

    Optimizacion: _auto_arima se calcula una sola vez y se reutiliza
    en arima y arima_trend.

    Returns
    -------
    dict {method_key: (df_forecast, label)}  — solo metodos exitosos.
    """
    order = arima_order if arima_order is not None else _auto_arima(series)
    dates = _future_bdays(series, days)

    runners = [
        ("arima",       lambda: _forecast_arima(series, days, order)),
        ("arima_trend", lambda: _forecast_arima_trend(series, days, order)),
        ("sarima",      lambda: _forecast_sarima(series, days)),
        ("stl_arima",   lambda: _forecast_stl_arima(series, days)),
        ("ets",         lambda: _forecast_ets(series, days)),
        ("linear",      lambda: _forecast_linear(series, days)),
        ("sma",         lambda: _forecast_sma(series, days)),
        ("prophet",     lambda: _forecast_prophet(series, days)),
        ("xgboost",     lambda: _forecast_xgboost(series, days)),
        ("lstm",        lambda: _forecast_lstm(series, days)),
    ]

    results = {}
    for key, fn in runners:
        try:
            mean, lo, hi, lbl = fn()
            results[key] = (_make_df(dates, mean, lo, hi), lbl)
        except Exception:
            pass  # ImportError para ML opcionales, o cualquier fallo numerico

    return results


def _build_ensemble(
    all_res: dict,
    series: pd.Series,
    steps: int,
) -> Tuple[pd.DataFrame, str]:
    """
    Combina los resultados individuales en un ensamblaje.

    Incertidumbre total = varianza entre modelos + varianza promedio intra-modelo.
    Esto propaga tanto el desacuerdo entre modelos como la incertidumbre
    estadistica de cada uno.
    """
    means  = np.array([df["forecast"].values for df, _ in all_res.values()])
    lowers = np.array([df["lower_ci"].values for df, _ in all_res.values()])
    uppers = np.array([df["upper_ci"].values for df, _ in all_res.values()])

    ens_mean    = means.mean(axis=0)
    between_var = means.var(axis=0)                                  # desacuerdo entre modelos
    within_var  = (((uppers - lowers) / (2 * 1.96)) ** 2).mean(axis=0)  # IC promedio intra-modelo
    combined_std = np.sqrt(between_var + within_var)

    dates  = _future_bdays(series, steps)
    ens_df = _make_df(
        dates,
        ens_mean,
        ens_mean - 1.96 * combined_std,
        ens_mean + 1.96 * combined_std,
    )
    label = f"Ensamblaje ({len(all_res)} modelos: {', '.join(all_res.keys())})"
    return ens_df, label


def _forecast_ensemble(
    series: pd.Series,
    steps: int,
    arima_order: Optional[Tuple[int, int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    all_res = forecast_all(series, steps, arima_order)
    if not all_res:
        raise ValueError("Ningun modelo disponible para el ensamblaje.")
    ens_df, label = _build_ensemble(all_res, series, steps)
    return (
        ens_df["forecast"].values,
        ens_df["lower_ci"].values,
        ens_df["upper_ci"].values,
        label,
    )


def forecast_with_breakdown(
    series: pd.Series,
    method: str = "ensemble",
    days: int = 7,
    arima_order: Optional[Tuple[int, int, int]] = None,
) -> Tuple[pd.DataFrame, str, Optional[dict]]:
    """
    Como forecast() pero para 'ensemble' tambien devuelve los resultados
    individuales de cada modelo.

    Returns
    -------
    (df_forecast, label, breakdown_dict_or_None)
      breakdown es {method_key: (df, label)} solo cuando method='ensemble'.
    """
    if method != "ensemble":
        df, label = forecast(series, method, days, arima_order)
        return df, label, None

    order   = arima_order if arima_order is not None else _auto_arima(series)
    all_res = forecast_all(series, days, order)
    if not all_res:
        raise ValueError("Ningun modelo disponible para el ensamblaje.")
    ens_df, label = _build_ensemble(all_res, series, days)
    return ens_df, label, all_res


# ── Dispatcher publico ─────────────────────────────────────────────────────

def forecast(
    series: pd.Series,
    method: str = "arima",
    days: int = 7,
    arima_order: Optional[Tuple[int, int, int]] = None,
) -> Tuple[pd.DataFrame, str]:
    """
    Ajusta el modelo y devuelve (df_forecast, etiqueta_modelo).

    df_forecast columnas: date, forecast, lower_ci, upper_ci
    """
    dates = _future_bdays(series, days)

    dispatch = {
        "ensemble":    lambda: _forecast_ensemble(series, days, arima_order),
        "arima":       lambda: _forecast_arima(series, days, arima_order),
        "arima_trend": lambda: _forecast_arima_trend(series, days, arima_order),
        "sarima":      lambda: _forecast_sarima(series, days),
        "stl_arima":   lambda: _forecast_stl_arima(series, days),
        "ets":         lambda: _forecast_ets(series, days),
        "linear":      lambda: _forecast_linear(series, days),
        "sma":         lambda: _forecast_sma(series, days),
        "prophet":     lambda: _forecast_prophet(series, days),
        "xgboost":     lambda: _forecast_xgboost(series, days),
        "lstm":        lambda: _forecast_lstm(series, days),
    }
    if method not in dispatch:
        raise ValueError(f"Metodo desconocido: '{method}'. Opciones: {list(dispatch)}")

    mean, lower, upper, label = dispatch[method]()
    return _make_df(dates, mean, lower, upper), label
