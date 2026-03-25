# Dollar Forecast

Pronóstico del tipo de cambio usando series temporales. Soporta múltiples métodos de predicción (ARIMA, ETS, Regresión lineal, SMA) y tres interfaces: CLI, escritorio (Tkinter) y web (Streamlit).

## Instalación

```bash
pip install -r requirements.txt
```

## Interfaces disponibles

### 1. CLI (`main.py`)

```bash
python main.py
python main.py --ticker EURUSD=X --days 5
```

Descarga los últimos 3 años de datos, auto-selecciona el mejor orden ARIMA por AIC y proyecta los próximos N días hábiles. Guarda `forecast.csv` y `forecast.png`.

**Opciones:**

| Flag | Descripción | Default |
|------|-------------|---------|
| `--ticker` | Par de divisas (Yahoo Finance) | `USDARS=X` |
| `--years` | Años de historia | `3` |
| `--days` | Días hábiles a pronosticar | `7` |
| `--order P D Q` | Orden ARIMA explícito | auto (AIC) |
| `--no-plot` | No abrir ventana del gráfico | — |

### 2. App de escritorio (`app.py`)

Interfaz Tkinter con tema oscuro, auto-refresh cada 60 segundos y módulo de estrategia de compra/venta.

```bash
python app.py
```

### 3. App web (`streamlit_app.py`)

Dashboard interactivo con Plotly y Streamlit.

```bash
streamlit run streamlit_app.py
```

## Métodos de pronóstico

| Método | Descripción |
|--------|-------------|
| `arima` | Auto-ARIMA (selección por AIC) |
| `ets` | Suavizado exponencial (Holt-Winters) |
| `linear` | Regresión lineal sobre tendencia |
| `sma` | Media móvil simple |

## Pares de divisas soportados

Cualquier ticker de Yahoo Finance. Ejemplos incluidos:

- `USDARS=X` — Dólar → Peso argentino
- `EURUSD=X` — Euro → Dólar
- `USDBRL=X` — Dólar → Real brasileño
- `USDCLP=X` — Dólar → Peso chileno
- `DX-Y.NYB` — Índice dólar (DXY)

## Módulo de estrategia

Dado el histórico y el pronóstico, calcula:

- **Tendencia** del período (alcista / bajista / lateral)
- **Mejor día** para comprar o vender
- **Señal**: `ACTUAR HOY`, `ESPERAR`, o `PRECAUCIÓN`
- **Riesgo** basado en el ancho del intervalo de confianza al 95%
- **P&L estimado** para un monto ingresado

## Salidas (CLI)

| Archivo | Descripción |
|---------|-------------|
| `forecast.csv` | Fecha, valor pronosticado e intervalo de confianza 95% |
| `forecast.png` | Gráfico histórico + pronóstico con banda de confianza |

## Metodología (ARIMA)

1. **Descarga**: `yfinance` recupera los precios de cierre diarios (con caché SQLite local).
2. **Estacionariedad**: prueba ADF para determinar el orden de integración *d*.
3. **Selección de modelo**: búsqueda en grilla (p ∈ 0–4, q ∈ 0–4) minimizando AIC.
4. **Pronóstico**: `SARIMAX` de `statsmodels` genera la predicción puntual y el intervalo de confianza al 95%.
