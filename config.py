# ── Configuración del proyecto ──────────────────────────────────────────────
# Par de divisas a analizar (Yahoo Finance ticker)
# Ejemplos: "USDARS=X"  (dólar → peso argentino)
#           "EURUSD=X"  (euro  → dólar)
#           "DX-Y.NYB"  (índice dólar DXY)
TICKER = "USDARS=X"

# Período de historia a descargar para entrenar el modelo
HISTORY_YEARS = 3          # años hacia atrás

# Días hábiles a pronosticar (1 semana ≈ 5 días hábiles)
FORECAST_DAYS = 7          # días calendario (se filtran fines de semana)

# Parámetros ARIMA (p, d, q)  ─ None = auto-selección via AIC
ARIMA_ORDER = None         # p.ej. (5, 1, 0) o None para auto

# Archivo de salida de la figura
OUTPUT_FIGURE = "forecast.png"
OUTPUT_CSV    = "forecast.csv"
