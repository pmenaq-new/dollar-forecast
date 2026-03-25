# -*- coding: utf-8 -*-
"""Dollar Forecast — Streamlit app."""

import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from data_fetcher import fetch_exchange_rate
from forecaster   import forecast as run_forecast, forecast_with_breakdown, METHODS
from strategy     import analyze

# ══════════════════════════════════════════════════════════════════════════
# PÁGINA
# ══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Dollar Forecast",
    page_icon="💵",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ── fondo ── */
[data-testid="stAppViewContainer"] { background:#07090f; }
[data-testid="stSidebar"]          { background:#0d1117; border-right:1px solid #1c2333; }
[data-testid="stHeader"]           { background:#07090f; }
body, p, label, span               { color:#c9d1d9 !important; }

/* ── métricas ── */
[data-testid="stMetric"]           { background:#0d1117; border:1px solid #1c2333;
                                     border-radius:10px; padding:14px 18px; }
[data-testid="stMetricLabel"] p    { color:#8b949e !important; font-size:12px !important; }
[data-testid="stMetricValue"]      { color:#e6edf3 !important; font-size:22px !important; }

/* ── tabs ── */
.stTabs [data-baseweb="tab-list"]  { background:#0d1117; border-radius:8px;
                                     border:1px solid #1c2333; }
.stTabs [data-baseweb="tab"]       { color:#8b949e; padding:8px 22px; font-weight:500; }
.stTabs [aria-selected="true"]     { color:#58a6ff !important;
                                     border-bottom:2px solid #58a6ff; }

/* ── botones ── */
.stButton>button                   { background:#238636; color:#fff; border:none;
                                     border-radius:6px; font-weight:600;
                                     padding:6px 18px; }
.stButton>button:hover             { background:#2ea043; }
.stButton>button[kind="secondary"] { background:#161b22; border:1px solid #30363d;
                                     color:#c9d1d9; }
.stButton>button[kind="secondary"]:hover { background:#1c2128; }

/* ── inputs ── */
.stNumberInput input, .stSelectbox div[data-baseweb="select"] > div {
    background:#0d1117 !important; border-color:#30363d !important;
    color:#c9d1d9 !important; }
.stSlider [data-testid="stTickBar"] { color:#8b949e; }

/* ── dataframe ── */
[data-testid="stDataFrame"] table  { background:#0d1117; }
thead tr th                        { background:#161b22 !important;
                                     color:#58a6ff !important; }
tbody tr:nth-child(odd) td         { background:#0d1117; }
tbody tr:nth-child(even) td        { background:#161b22; }

/* ── signal cards ── */
.sig-box   { border-radius:10px; padding:16px 20px; text-align:center; margin:8px 0; }
.sig-act   { background:#0d2818; border:1px solid #238636; }
.sig-esp   { background:#272115; border:1px solid #9e6a03; }
.sig-prec  { background:#2d1b00; border:1px solid #d29922; }

/* ── divider ── */
hr { border-color:#1c2333 !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════
# CONSTANTES
# ══════════════════════════════════════════════════════════════════════════
TICKERS = {
    "USD -> CLP": "USDCLP=X",
    "USD -> ARS": "USDARS=X",
    "USD -> BRL": "USDBRL=X",
    "USD -> MXN": "USDMXN=X",
    "USD -> PEN": "USDPEN=X",
    "USD -> COP": "USDCOP=X",
    "EUR -> USD": "EURUSD=X",
    "Indice Dolar (DXY)": "DX-Y.NYB",
}
TICKER_NAMES  = list(TICKERS.keys())
TICKER_VALUES = list(TICKERS.values())

BASE_CURRENCY = {
    "USDCLP=X":"CLP","USDARS=X":"ARS","USDBRL=X":"BRL","USDMXN=X":"MXN",
    "USDPEN=X":"PEN","USDCOP=X":"COP","EURUSD=X":"USD","DX-Y.NYB":"pts",
}

METHOD_KEYS  = list(METHODS.keys())
METHOD_NAMES = list(METHODS.values())

METHOD_TIME  = {
    "ensemble":"~2-3 min","arima":"~20s","ets":"~1s","linear":"<1s","sma":"<1s",
    "prophet":"~15s","xgboost":"~5s","lstm":"~60s",
}

SIGNAL_CFG = {
    "ACTUAR HOY": ("sig-act",  "#3fb950", "✅"),
    "ESPERAR":    ("sig-esp",  "#d29922", "⏳"),
    "PRECAUCION": ("sig-prec", "#e3b341", "⚠️"),
}

# ══════════════════════════════════════════════════════════════════════════
# SESSION STATE — inicializar UNA SOLA VEZ con defaults
# ══════════════════════════════════════════════════════════════════════════
def _init(key, val):
    if key not in st.session_state:
        st.session_state[key] = val

_init("w_ticker",    TICKER_NAMES[0])    # "USD -> CLP"
_init("w_method",    METHOD_NAMES[0])    # nombre legible del método
_init("w_horizon",   7)
_init("w_years",     3)
_init("w_hist_days", 365)
_init("auto_ref",    True)
# parámetros "aplicados" (los que generaron el último forecast)
_init("ap_ticker",  TICKER_VALUES[0])   # ticker code
_init("ap_method",  METHOD_KEYS[0])     # method key
_init("ap_horizon", 7)
_init("ap_years",   3)
_init("first_load", True)
_init("strategy_result", None)

# ══════════════════════════════════════════════════════════════════════════
# CACHE
# ══════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=60, show_spinner=False)
def get_series(ticker: str, years: int) -> pd.Series:
    return fetch_exchange_rate(ticker, years)

@st.cache_data(ttl=300, show_spinner=False)
def get_forecast(ticker: str, method: str, days: int, years: int):
    series = fetch_exchange_rate(ticker, years)
    df, label, breakdown = forecast_with_breakdown(series, method=method, days=days)
    return df, label, breakdown

# ══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 💵 Dollar Forecast")
    st.divider()

    # ── Widgets con key= → persisten automáticamente en session_state ────
    st.markdown("#### Par de divisas")
    st.selectbox("Par", TICKER_NAMES, key="w_ticker")

    st.divider()
    st.markdown("#### Modelo de pronóstico")
    st.selectbox("Método", METHOD_NAMES, key="w_method",
                  help="Prophet/XGBoost/LSTM requieren paquetes extras")
    mk = METHOD_KEYS[METHOD_NAMES.index(st.session_state.w_method)]
    st.caption(f"Tiempo de entrenamiento estimado: **{METHOD_TIME.get(mk,'?')}**")

    st.divider()
    st.markdown("#### Horizonte y datos")

    col_h, col_y = st.columns(2)
    with col_h:
        st.number_input("Horizonte\n(días háb.)", 1, 30, key="w_horizon", step=1)
    with col_y:
        st.number_input("Histórico\n(años)", 1, 5, key="w_years", step=1)

    st.slider("Días visibles en el gráfico", 60, 730, key="w_hist_days")

    # ── Detectar cambios pendientes ───────────────────────────────────────
    cur = {
        "ticker":  TICKERS[st.session_state.w_ticker],
        "method":  METHOD_KEYS[METHOD_NAMES.index(st.session_state.w_method)],
        "horizon": int(st.session_state.w_horizon),
        "years":   int(st.session_state.w_years),
    }
    applied = {
        "ticker":  st.session_state.ap_ticker,
        "method":  st.session_state.ap_method,
        "horizon": st.session_state.ap_horizon,
        "years":   st.session_state.ap_years,
    }
    changed = cur != applied

    st.divider()

    if changed:
        st.info("Hay cambios pendientes", icon="🔄")

    if st.button("✅  Aplicar cambios", use_container_width=True,
                  type="primary" if changed else "secondary",
                  disabled=not changed):
        st.session_state.ap_ticker  = cur["ticker"]
        st.session_state.ap_method  = cur["method"]
        st.session_state.ap_horizon = cur["horizon"]
        st.session_state.ap_years   = cur["years"]
        st.session_state.strategy_result = None
        st.rerun()

    st.divider()
    auto_ref = st.toggle("Auto-refresh (60 s)", key="auto_ref")
    if st.button("🔄  Actualizar datos ahora", use_container_width=True):
        get_series.clear()
        get_forecast.clear()
        st.rerun()

    st.divider()
    st.markdown("##### Paquetes ML/DL")
    for pkg, lbl in [("prophet","Prophet"),("xgboost","XGBoost"),("tensorflow","LSTM")]:
        try:
            __import__(pkg)
            st.success(f"✅ {lbl} instalado")
        except ImportError:
            st.warning(f"⚠️ {lbl} — pip install {pkg}")

# ── Auto-refresh (preserva session state, NO hace location.reload) ────────
if st.session_state.auto_ref:
    st_autorefresh(interval=60_000, key="autorefresh_counter")

# ── Primera carga: sincronizar applied con widgets ────────────────────────
if st.session_state.first_load:
    st.session_state.ap_ticker  = TICKERS[st.session_state.w_ticker]
    st.session_state.ap_method  = METHOD_KEYS[METHOD_NAMES.index(st.session_state.w_method)]
    st.session_state.ap_horizon = int(st.session_state.w_horizon)
    st.session_state.ap_years   = int(st.session_state.w_years)
    st.session_state.first_load = False

# ── Leer parámetros APLICADOS para toda la computación ───────────────────
ticker      = st.session_state.ap_ticker
method_key  = st.session_state.ap_method
horizon     = st.session_state.ap_horizon
years_data  = st.session_state.ap_years
hist_days   = int(st.session_state.w_hist_days)
base        = BASE_CURRENCY[ticker]
ticker_name = TICKER_NAMES[TICKER_VALUES.index(ticker)]
method_label = METHODS[method_key]

# ══════════════════════════════════════════════════════════════════════════
# CARGA DE DATOS
# ══════════════════════════════════════════════════════════════════════════
with st.spinner(f"Cargando {ticker_name} · {method_label}..."):
    try:
        series                        = get_series(ticker, years_data)
        forecast_df, label, breakdown = get_forecast(ticker, method_key, horizon, years_data)
    except ImportError as e:
        st.error(f"**Paquete faltante:** {e}")
        st.stop()
    except Exception as e:
        st.error(f"**Error al cargar datos:** {e}")
        st.stop()

cur_price   = float(series.iloc[-1])
prev_price  = float(series.iloc[-2]) if len(series) > 1 else cur_price
day_chg     = cur_price - prev_price
day_chg_pct = day_chg / prev_price * 100 if prev_price else 0
fc_end      = float(forecast_df["forecast"].iloc[-1])
fc_end_pct  = (fc_end - cur_price) / cur_price * 100
fc_dates    = pd.to_datetime(forecast_df["date"])

# ══════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════
st.markdown(f"## 💵 {ticker_name}")
st.caption(
    f"Modelo: **{label}** &nbsp;|&nbsp; "
    f"Ticker: `{ticker}` &nbsp;|&nbsp; "
    f"Datos: {len(series):,} obs &nbsp;|&nbsp; "
    f"Actualizado: {datetime.datetime.now().strftime('%H:%M:%S')}"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Precio actual",   f"{cur_price:,.2f}",
           f"{day_chg:+.2f} ({day_chg_pct:+.2f}%)")
c2.metric("Pronóstico final", f"{fc_end:,.2f}", f"{fc_end_pct:+.2f}%")
c3.metric("Horizonte",        f"{horizon} días háb.",
           f"hasta {forecast_df['date'].iloc[-1]}")
c4.metric("Datos históricos", f"{len(series):,} obs", f"{years_data} años")

st.divider()

# ══════════════════════════════════════════════════════════════════════════
# GRÁFICO PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════
recent = series.iloc[-hist_days:]

# Rango Y ajustado a los datos visibles (evita que el IC aplaste el histórico)
all_y  = (list(recent.values) +
          list(forecast_df["forecast"]) +
          list(forecast_df["upper_ci"]) +
          list(forecast_df["lower_ci"]))
y_pad  = (max(all_y) - min(all_y)) * 0.05
y_rng  = [min(all_y) - y_pad, max(all_y) + y_pad]

fig = go.Figure()

# Área histórica
fig.add_trace(go.Scatter(
    x=recent.index, y=recent.values,
    fill="tozeroy", fillcolor="rgba(88,166,255,0.05)",
    line=dict(color="rgba(0,0,0,0)"),
    showlegend=False, hoverinfo="skip",
))
# Línea histórica
fig.add_trace(go.Scatter(
    x=recent.index, y=recent.values,
    name="Histórico", mode="lines",
    line=dict(color="#58a6ff", width=1.8),
    hovertemplate="<b>%{x|%d %b %Y}</b><br>%{y:,.2f}<extra>Histórico</extra>",
))
# Conectar último punto histórico con primer pronóstico
fig.add_trace(go.Scatter(
    x=[recent.index[-1], fc_dates.iloc[0]],
    y=[cur_price, float(forecast_df["forecast"].iloc[0])],
    mode="lines", showlegend=False,
    line=dict(color="#f0883e", width=1.5, dash="dot"),
    hoverinfo="skip",
))
# Banda IC 95 %
fig.add_trace(go.Scatter(
    x=list(fc_dates) + list(fc_dates[::-1]),
    y=list(forecast_df["upper_ci"]) + list(forecast_df["lower_ci"][::-1]),
    fill="toself", fillcolor="rgba(240,136,62,0.12)",
    line=dict(color="rgba(0,0,0,0)"),
    name="IC 95%", hoverinfo="skip",
))
# Línea de pronóstico
fig.add_trace(go.Scatter(
    x=fc_dates, y=forecast_df["forecast"],
    name="Pronóstico", mode="lines+markers",
    line=dict(color="#f0883e", width=2.5, dash="dash"),
    marker=dict(size=8, color="#f0883e",
                line=dict(color="#07090f", width=1.5)),
    customdata=np.stack([forecast_df["lower_ci"], forecast_df["upper_ci"]], axis=1),
    hovertemplate=(
        "<b>%{x|%d %b %Y}</b><br>"
        "Pronóstico: <b>%{y:,.2f}</b><br>"
        "IC 95%%: %{customdata[0]:,.2f} – %{customdata[1]:,.2f}"
        "<extra>Pronóstico</extra>"
    ),
))
# Línea "hoy"
fig.add_vline(
    x=recent.index[-1].timestamp() * 1000,
    line_width=1, line_dash="dot", line_color="#3d444d",
    annotation_text="  hoy",
    annotation_font_color="#8b949e",
    annotation_position="top left",
)
# Línea precio actual
fig.add_hline(
    y=cur_price, line_width=1, line_dash="dot", line_color="#3d444d",
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#07090f",
    plot_bgcolor="#0d1117",
    title=dict(
        text=f"<b>{ticker_name}</b>  ·  {method_label}  ·  horizonte {horizon} días",
        font=dict(size=14, color="#e6edf3"),
    ),
    xaxis=dict(
        gridcolor="#161b22", tickfont=dict(color="#8b949e", size=11),
        showline=True, linecolor="#1c2333",
    ),
    yaxis=dict(
        gridcolor="#161b22", tickfont=dict(color="#8b949e", size=11),
        tickformat=",.0f", range=y_rng,
        showline=True, linecolor="#1c2333",
    ),
    legend=dict(
        bgcolor="#0d1117", bordercolor="#1c2333", borderwidth=1,
        font=dict(color="#c9d1d9", size=12),
        orientation="h", yanchor="bottom", y=1.02,
    ),
    hovermode="x unified",
    height=460,
    margin=dict(l=12, r=12, t=50, b=12),
)
st.plotly_chart(fig, key="chart_1", use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════
tab_fc, tab_str, tab_models = st.tabs([
    "📋  Pronóstico detallado",
    "💡  Planificador de operaciones",
    "🤖  Modelos disponibles",
])

# ── Tab 1 ─────────────────────────────────────────────────────────────────
with tab_fc:
    col_t, col_s = st.columns([3, 1], gap="large")

    with col_t:
        st.markdown("#### Tabla de pronóstico")
        disp = forecast_df.rename(columns={
            "date":"Fecha","forecast":"Pronóstico",
            "lower_ci":"Mín IC 95%","upper_ci":"Máx IC 95%"
        }).copy()
        for c in ["Pronóstico","Mín IC 95%","Máx IC 95%"]:
            disp[c] = disp[c].map("{:,.2f}".format)
        st.dataframe(disp, use_container_width=True, hide_index=True)

    with col_s:
        st.markdown("#### Resumen")
        fv = forecast_df["forecast"]
        var_t = (fv.iloc[-1] - fv.iloc[0]) / fv.iloc[0] * 100
        ic_w  = ((forecast_df["upper_ci"] - forecast_df["lower_ci"]) / fv * 100).mean()
        st.metric("Mínimo",         f"{fv.min():,.2f}")
        st.metric("Máximo",         f"{fv.max():,.2f}")
        st.metric("Promedio",       f"{fv.mean():,.2f}")
        st.metric("Variación",      f"{var_t:+.2f}%")
        st.metric("Incertidumbre",  f"±{ic_w/2:.1f}%",
                   help="Mitad del ancho medio del IC 95%")

    # ── Breakdown de modelos (solo ensamblaje) ────────────────────────────
    if breakdown:
        st.markdown("#### Contribución de cada modelo")
        import plotly.colors as pc
        palette = pc.qualitative.Plotly
        fig_bd = go.Figure()
        for i, (mkey, (mdf, mlbl)) in enumerate(breakdown.items()):
            color = palette[i % len(palette)]
            mdates = pd.to_datetime(mdf["date"])
            fig_bd.add_trace(go.Scatter(
                x=mdates, y=mdf["forecast"],
                mode="lines+markers",
                name=mlbl.split("  ")[0][:30],
                line=dict(color=color, width=1.5, dash="dot"),
                marker=dict(size=5),
                opacity=0.75,
                hovertemplate=f"<b>{mkey}</b><br>%{{x|%d %b}}: %{{y:,.2f}}<extra></extra>",
            ))
        # Ensamblaje encima
        fig_bd.add_trace(go.Scatter(
            x=fc_dates, y=forecast_df["forecast"],
            mode="lines+markers", name="Ensamblaje",
            line=dict(color="#ffffff", width=3),
            marker=dict(size=9, color="#ffffff",
                        line=dict(color="#07090f", width=1.5)),
            hovertemplate="<b>Ensamblaje</b><br>%{x|%d %b}: <b>%{y:,.2f}</b><extra></extra>",
        ))
        fig_bd.add_hline(y=cur_price, line_dash="dot", line_color="#3d444d")
        fig_bd.update_layout(
            template="plotly_dark", paper_bgcolor="#07090f", plot_bgcolor="#0d1117",
            height=340, margin=dict(l=12, r=12, t=10, b=12),
            xaxis=dict(gridcolor="#161b22", tickfont=dict(color="#8b949e")),
            yaxis=dict(gridcolor="#161b22", tickfont=dict(color="#8b949e"),
                       tickformat=",.0f"),
            legend=dict(bgcolor="#0d1117", bordercolor="#1c2333", borderwidth=1,
                        font=dict(color="#c9d1d9", size=11),
                        orientation="h", yanchor="bottom", y=1.02),
            hovermode="x unified",
        )
        st.plotly_chart(fig_bd, key="chart_breakdown", use_container_width=True)

        # Tabla comparativa de valores finales por modelo
        with st.expander("📊  Valores finales por modelo"):
            rows = []
            for mkey, (mdf, mlbl) in breakdown.items():
                fv_m  = mdf["forecast"]
                var_m = (fv_m.iloc[-1] - fv_m.iloc[0]) / fv_m.iloc[0] * 100
                rows.append({
                    "Modelo":     mlbl.split("  ")[0][:40],
                    "Último":     f"{fv_m.iloc[-1]:,.2f}",
                    "Mínimo":     f"{fv_m.min():,.2f}",
                    "Máximo":     f"{fv_m.max():,.2f}",
                    "Variación":  f"{var_m:+.2f}%",
                })
            st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True, hide_index=True,
            )

    # Gráfico IC por día
    st.markdown("#### Rango del IC 95% por día")
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=fc_dates,
        y=forecast_df["upper_ci"] - forecast_df["lower_ci"],
        base=forecast_df["lower_ci"],
        name="IC 95%",
        marker=dict(color="rgba(88,166,255,0.25)", line=dict(color="#58a6ff", width=1)),
        hovertemplate="IC: %{base:,.2f} – %{y:,.2f}<extra></extra>",
    ))
    fig2.add_trace(go.Scatter(
        x=fc_dates, y=fv,
        mode="lines+markers", name="Pronóstico",
        line=dict(color="#f0883e", width=2.5),
        marker=dict(size=9, color="#f0883e"),
        hovertemplate="%{x|%d %b}: <b>%{y:,.2f}</b><extra></extra>",
    ))
    fig2.add_hline(y=cur_price, line_dash="dot", line_color="#8b949e",
                   annotation_text=f"Actual: {cur_price:,.2f}",
                   annotation_font_color="#8b949e")
    fig2.update_layout(
        template="plotly_dark", paper_bgcolor="#07090f", plot_bgcolor="#0d1117",
        height=280, margin=dict(l=12, r=12, t=10, b=12),
        xaxis=dict(gridcolor="#161b22", tickfont=dict(color="#8b949e")),
        yaxis=dict(gridcolor="#161b22", tickfont=dict(color="#8b949e"),
                   tickformat=",.0f"),
        legend=dict(bgcolor="#0d1117", font=dict(color="#c9d1d9")),
    )
    st.plotly_chart(fig2, key="chart_2", use_container_width=True)

# ── Tab 2: Estrategia ─────────────────────────────────────────────────────
with tab_str:
    cfg_col, res_col = st.columns([1, 2], gap="large")

    with cfg_col:
        st.markdown("#### Configurar operación")
        op_label = st.radio("Tipo", ["Comprar USD", "Vender USD"], horizontal=True,
                             key="strat_op")
        op_key   = "compra" if op_label == "Comprar USD" else "venta"
        cur_hint = base if op_key == "compra" else "USD"
        amount   = st.number_input(f"Monto ({cur_hint})", min_value=0.0,
                                    value=1_000_000.0, step=100_000.0,
                                    format="%.0f", key="strat_amount")
        if st.button("🔍  Analizar", use_container_width=True, key="strat_btn"):
            st.session_state.strategy_result = analyze(
                series, forecast_df, op_key, float(amount))

    # Ejecutar análisis inicial automáticamente
    if st.session_state.strategy_result is None:
        st.session_state.strategy_result = analyze(
            series, forecast_df, op_key, float(amount))

    r = st.session_state.strategy_result

    with res_col:
        css, color, icon = SIGNAL_CFG.get(r.signal, ("sig-prec","#d29922","⚠️"))
        st.markdown(f"""
        <div class="sig-box {css}">
          <span style="font-size:26px">{icon}</span>
          <div style="font-size:22px;font-weight:700;color:{color};margin:4px 0">
            {r.signal}</div>
          <div style="font-size:13px;color:#8b949e">{r.signal_reason}</div>
        </div>""", unsafe_allow_html=True)

        g1, g2, g3 = st.columns(3)
        arrow = "▲" if r.trend_pct > 0.3 else ("▼" if r.trend_pct < -0.3 else "►")
        with g1:
            st.metric("Tendencia", f"{arrow} {r.trend_label}", f"{r.trend_pct:+.2f}%")
        with g2:
            st.metric("Mejor día", str(r.best_day), f"{r.best_price:,.2f}")
        with g3:
            rk_color = {"Bajo":"normal","Moderado":"off","Alto":"inverse"}
            st.metric("Riesgo IC", r.risk, f"±{r.risk_pct:.1f}%")

    # P&L
    if float(amount) > 0:
        st.divider()
        st.markdown("#### Estimación de resultado")
        unit_out = "USD" if op_key == "compra" else base
        fmt = "{:,.4f}" if op_key == "compra" else "{:,.2f}"

        p1, p2, p3 = st.columns(3)
        with p1:
            st.metric(f"Si operas HOY → {unit_out}",
                       fmt.format(r.amount_out_today))
        with p2:
            d_fmt = f"{r.extra:+.4f}" if op_key=="compra" else f"{r.extra:+,.2f}"
            st.metric(f"Si esperas {r.best_day} → {unit_out}",
                       fmt.format(r.amount_out_best), delta=d_fmt)
        with p3:
            pct = r.extra / r.amount_out_today * 100 if r.amount_out_today else 0
            st.metric("Mejora potencial", f"{pct:+.3f}%")

        # Gráfico pronóstico con mejor día
        best_ts = pd.Timestamp(r.best_day)
        fig3 = go.Figure()
        fig3.add_vrect(
            x0=str(best_ts - pd.Timedelta(hours=12)),
            x1=str(best_ts + pd.Timedelta(hours=12)),
            fillcolor="rgba(63,185,80,0.12)", line_width=0,
            annotation_text="mejor día",
            annotation_font_color="#3fb950",
        )
        fig3.add_trace(go.Scatter(
            x=fc_dates, y=forecast_df["upper_ci"],
            mode="lines", showlegend=False,
            line=dict(color="#3d444d", dash="dot", width=1), hoverinfo="skip",
        ))
        fig3.add_trace(go.Scatter(
            x=fc_dates, y=forecast_df["lower_ci"],
            mode="lines", showlegend=False,
            line=dict(color="#3d444d", dash="dot", width=1),
            fill="tonexty", fillcolor="rgba(61,68,77,0.2)", hoverinfo="skip",
        ))
        fig3.add_trace(go.Scatter(
            x=fc_dates, y=forecast_df["forecast"],
            mode="lines+markers", name="Pronóstico",
            line=dict(color="#58a6ff", width=2.5),
            marker=dict(size=10, color="#58a6ff"),
            hovertemplate="<b>%{x|%d %b}</b><br>%{y:,.2f}<extra></extra>",
        ))
        fig3.add_hline(y=cur_price, line_dash="dash", line_color="#3fb950",
                       annotation_text=f"Actual: {cur_price:,.2f}",
                       annotation_font_color="#3fb950")
        fig3.update_layout(
            template="plotly_dark", paper_bgcolor="#07090f", plot_bgcolor="#0d1117",
            height=300, margin=dict(l=12, r=12, t=10, b=12),
            xaxis=dict(gridcolor="#161b22", tickfont=dict(color="#8b949e")),
            yaxis=dict(gridcolor="#161b22", tickfont=dict(color="#8b949e"),
                       tickformat=",.0f"),
        )
        st.plotly_chart(fig3, key="chart_3", use_container_width=True)

    with st.expander("ℹ️  Lógica de la señal"):
        st.markdown(f"""
**Modelo:** `{label}`

| Señal | Criterio |
|-------|----------|
| ✅ **ACTUAR HOY** | El precio empeora >0.5% a lo largo del horizonte para tu operación |
| ⏳ **ESPERAR** | Hay un día con al menos 0.5% de ventaja respecto al precio actual |
| ⚠️ **PRECAUCIÓN** | Diferencia <0.5% — dentro del margen de ruido estadístico |

**Riesgo** = ancho promedio del IC 95% / precio: `<2%` Bajo · `2-5%` Moderado · `>5%` Alto

> Este análisis es orientativo y no constituye asesoramiento financiero.
""")

# ── Tab 3: Modelos ────────────────────────────────────────────────────────
with tab_models:
    st.markdown("### Modelos disponibles")
    data_models = [
        ("ARIMA (auto-AIC)", "Serie temporal clásica", None,
         "Busca automáticamente el orden óptimo (p,d,q) por AIC. "
         "Robusto para series con tendencia.",
         ["Intervalos exactos","Sin dependencias extras"],
         ["Lento en auto-selección (~20s)","No captura no-linealidades"]),
        ("Suaviz. Exponencial (ETS)", "Serie temporal clásica", None,
         "Holt-Winters con tendencia amortiguada. Pondera más el pasado reciente.",
         ["Muy rápido","Efectivo en datos financieros"],
         ["No modela estacionalidad compleja"]),
        ("Tendencia Lineal", "Estadística básica", None,
         "Regresión lineal sobre los últimos 90 días.",
         ["Instantáneo","Muy interpretable"],
         ["Solo captura tendencias lineales","Sin memoria de ciclos"]),
        ("Media Móvil (SMA-20)", "Estadística básica", None,
         "Media móvil de 20 días con deriva implícita.",
         ["Instantáneo","Baseline sólido"],
         ["No captura cambios de tendencia"]),
        ("Prophet (Meta)", "ML especializado", "prophet",
         "Modelo aditivo con estacionalidad semanal y anual automática. "
         "Detecta puntos de cambio (changepoints).",
         ["Estacionalidad automática","Robusto ante faltantes"],
         ["Requiere prophet (~15s)","Puede sobreajustar la tendencia"]),
        ("XGBoost", "Machine Learning", "xgboost",
         "Gradient Boosting con 20 lags, medias móviles y tendencia lineal como features.",
         ["Captura no-linealidades","Rápido","Competitivo vs ARIMA"],
         ["IC aproximado por residuos","Necesita scikit-learn"]),
        ("LSTM", "Deep Learning", "tensorflow",
         "Red neuronal recurrente con dos capas LSTM y Dropout. "
         "Captura dependencias de largo plazo.",
         ["Aprende patrones complejos","Mejora con más datos"],
         ["Requiere TensorFlow (~60s en CPU)","IC aproximado"]),
    ]

    for name, tipo, pkg, desc, pros, cons in data_models:
        avail = True
        if pkg:
            try: __import__(pkg)
            except ImportError: avail = False
        badge = "✅" if (avail or not pkg) else f"⚠️ pip install {pkg}"
        with st.expander(f"**{name}** — {tipo}  ·  {badge}"):
            st.write(desc)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**✅ Ventajas**")
                for p in pros: st.markdown(f"- {p}")
            with c2:
                st.markdown("**⚠️ Limitaciones**")
                for c in cons: st.markdown(f"- {c}")
            if pkg and not avail:
                st.code(f"pip install {pkg}")

    st.divider()
    st.markdown("#### Comparativa rápida")
    st.dataframe(pd.DataFrame({
        "Modelo":        ["ARIMA","ETS","Lineal","SMA","Prophet","XGBoost","LSTM"],
        "Velocidad":     ["★★★☆☆","★★★★★","★★★★★","★★★★★","★★★☆☆","★★★★☆","★★☆☆☆"],
        "No-lineal":     ["★★☆☆☆","★★☆☆☆","★☆☆☆☆","★☆☆☆☆","★★★☆☆","★★★★☆","★★★★★"],
        "Estacionalidad":["★★☆☆☆","★★☆☆☆","★☆☆☆☆","★☆☆☆☆","★★★★★","★★★☆☆","★★★☆☆"],
        "Datos mín.":    ["100","50","30","30","365","200","500"],
        "Instalar":      ["—","—","—","—","prophet","xgboost","tensorflow"],
    }), use_container_width=True, hide_index=True)
