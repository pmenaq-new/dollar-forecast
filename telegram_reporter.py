# -*- coding: utf-8 -*-
"""
Generador y enviador del reporte diario de Dollar Forecast por Telegram.

Uso standalone (envío inmediato para prueba):
    python telegram_reporter.py

Variables de entorno (en .env):
    TELEGRAM_BOT_TOKEN  — token del bot de @BotFather
    TELEGRAM_CHAT_ID    — tu chat ID numérico
    REPORT_METHOD       — método de pronóstico (default: stl_arima)
    REPORT_HORIZON      — días hábiles a pronosticar (default: 7)
    REPORT_YEARS        — años de historial (default: 3)
    REPORT_OPERATION    — 'compra' o 'venta' (default: compra)
"""

import os
import datetime
import requests
import pandas as pd
from dotenv import load_dotenv

from data_fetcher import fetch_exchange_rate
from forecaster import forecast as run_forecast
from strategy import analyze

load_dotenv()

# ── Configuración via .env ─────────────────────────────────────────────────
BOT_TOKEN  = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID    = os.getenv("TELEGRAM_CHAT_ID", "")
METHOD     = os.getenv("REPORT_METHOD", "stl_arima")
HORIZON    = int(os.getenv("REPORT_HORIZON", "7"))
YEARS      = int(os.getenv("REPORT_YEARS", "3"))
OPERATION  = os.getenv("REPORT_OPERATION", "compra")

# ── Pares a analizar ───────────────────────────────────────────────────────
TICKERS = {
    "USD/ARS": "USDARS=X",
    "USD/BRL": "USDBRL=X",
    "USD/CLP": "USDCLP=X",
    "USD/MXN": "USDMXN=X",
    "USD/PEN": "USDPEN=X",
    "USD/COP": "USDCOP=X",
    "EUR/USD": "EURUSD=X",
    "DXY":     "DX-Y.NYB",
}

FLAGS = {
    "USD/ARS": "🇦🇷",
    "USD/BRL": "🇧🇷",
    "USD/CLP": "🇨🇱",
    "USD/MXN": "🇲🇽",
    "USD/PEN": "🇵🇪",
    "USD/COP": "🇨🇴",
    "EUR/USD": "🇪🇺",
    "DXY":     "📊",
}

SIGNAL_EMOJI = {
    "ACTUAR HOY": "✅",
    "ESPERAR":    "⏳",
    "PRECAUCION": "⚠️",
}

TREND_EMOJI = {
    "Alcista": "📈",
    "Bajista": "📉",
    "Lateral": "➡️",
}

RISK_EMOJI = {
    "Bajo":     "🟢",
    "Moderado": "🟡",
    "Alto":     "🔴",
}

DAYS_ES   = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
MONTHS_ES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun",
             "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
MONTHS_FULL = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
               "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"]


def _fmt_price(pair: str, price: float) -> str:
    if pair in ("USD/ARS", "USD/COP"):
        return f"{price:,.0f}"
    elif pair == "USD/CLP":
        return f"{price:,.1f}"
    elif pair == "DXY":
        return f"{price:.2f} pts"
    else:
        return f"{price:.4f}"


def _fmt_day(ts) -> str:
    """Convierte un timestamp a texto legible en español."""
    try:
        d = pd.Timestamp(ts).date()
        today = datetime.date.today()
        delta = (d - today).days
        if delta == 0:
            return "Hoy"
        elif delta == 1:
            return "Mañana"
        elif delta == -1:
            return "Ayer"
        else:
            return f"{DAYS_ES[d.weekday()]} {d.day} {MONTHS_ES[d.month - 1]}"
    except Exception:
        return str(ts)


def _analyze_pair(name: str, ticker: str) -> dict:
    """Descarga, pronostica y analiza un par. Retorna dict con resultados."""
    try:
        series = fetch_exchange_rate(ticker, YEARS)

        forecast_df, _label = run_forecast(series, method=METHOD, days=HORIZON)

        res = analyze(series, forecast_df, OPERATION)

        fc = forecast_df["forecast"].values

        # Estadísticas adicionales
        daily_chg = (
            (series.iloc[-1] - series.iloc[-2]) / series.iloc[-2] * 100
            if len(series) > 1 else 0.0
        )
        week_chg = (
            (series.iloc[-1] - series.iloc[-6]) / series.iloc[-6] * 100
            if len(series) >= 6 else 0.0
        )
        vol_30d = (
            series.iloc[-30:].std() / series.iloc[-30:].mean() * 100
            if len(series) >= 30 else 0.0
        )
        # Rango del pronóstico: diferencia entre máx y mín esperado
        fc_range_pct = (fc.max() - fc.min()) / fc[0] * 100

        return {
            "ok":             True,
            "name":           name,
            "ticker":         ticker,
            "current":        res.current_price,
            "daily_chg":      daily_chg,
            "week_chg":       week_chg,
            "vol_30d":        vol_30d,
            "trend_label":    res.trend_label,
            "trend_pct":      res.trend_pct,
            "signal":         res.signal,
            "signal_reason":  res.signal_reason,
            "risk":           res.risk,
            "risk_pct":       res.risk_pct,
            "best_day":       res.best_day,
            "best_price":     res.best_price,
            "price_diff_pct": res.price_diff_pct,
            "fc_range_pct":   fc_range_pct,
        }
    except Exception as exc:
        return {"ok": False, "name": name, "ticker": ticker, "error": str(exc)}


def _build_messages(results: list) -> list:
    """
    Construye la lista de mensajes Telegram (HTML) para el reporte.
    Separa en múltiples mensajes respetando el límite de 4096 chars.
    """
    now = datetime.datetime.now()
    date_str = (
        f"{DAYS_ES[now.weekday()]} {now.day} de "
        f"{MONTHS_FULL[now.month - 1]} {now.year}  |  {now.strftime('%H:%M')} hs"
    )

    ok  = [r for r in results if r["ok"]]
    err = [r for r in results if not r["ok"]]

    # ── Mensaje 1: encabezado + análisis por par ───────────────────────────
    header = [
        "💵 <b>DOLLAR FORECAST — Reporte Diario</b>",
        f"📅 {date_str}",
        f"🔮 Método: <i>{METHOD.upper()}</i>  |  Horizonte: {HORIZON} días",
        "",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
    ]

    pair_blocks = []
    for r in ok:
        flag       = FLAGS.get(r["name"], "🌐")
        price_str  = _fmt_price(r["name"], r["current"])
        daily      = r["daily_chg"]
        daily_str  = f"+{daily:.2f}%" if daily >= 0 else f"{daily:.2f}%"
        daily_e    = "🔺" if daily > 0.05 else ("🔻" if daily < -0.05 else "▪️")
        sig_e      = SIGNAL_EMOJI.get(r["signal"], "❓")
        trend_e    = TREND_EMOJI.get(r["trend_label"], "➡️")
        risk_e     = RISK_EMOJI.get(r["risk"], "🟡")
        best_str   = _fmt_day(r["best_day"])

        block = "\n".join([
            f"{flag} <b>{r['name']}</b>  -&gt;  <b>{price_str}</b>  {daily_e} {daily_str}",
            f"   {trend_e} Tendencia: {r['trend_label']} ({r['trend_pct']:+.2f}%)",
            f"   {sig_e} Señal: <b>{r['signal']}</b>",
            f"   {risk_e} Riesgo: {r['risk']} (IC +-{r['risk_pct']:.1f}%)",
            f"   Mejor momento: {_html_escape(best_str)} ({r['price_diff_pct']:+.2f}%)",
            f"   <i>{_html_escape(r['signal_reason'])}</i>",
        ])
        pair_blocks.append(block)

    # ── Mensaje 2: estadísticas + decisiones ──────────────────────────────
    alcistas  = [r for r in ok if r["trend_label"] == "Alcista"]
    bajistas  = [r for r in ok if r["trend_label"] == "Bajista"]
    laterales = [r for r in ok if r["trend_label"] == "Lateral"]

    act_hoy = [r["name"] for r in ok if r["signal"] == "ACTUAR HOY"]
    esperar = [r["name"] for r in ok if r["signal"] == "ESPERAR"]
    precauc = [r["name"] for r in ok if r["signal"] == "PRECAUCION"]

    max_move = max(ok, key=lambda r: abs(r["trend_pct"]),   default=None)
    min_risk = min(ok, key=lambda r: r["risk_pct"],          default=None)
    max_vol  = max(ok, key=lambda r: r["vol_30d"],           default=None)
    max_rng  = max(ok, key=lambda r: r["fc_range_pct"],      default=None)

    stats = [
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        "📊 <b>ESTADÍSTICAS DEL DÍA</b>",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        (f"📈 Alcistas: <b>{len(alcistas)}</b>  |  "
         f"📉 Bajistas: <b>{len(bajistas)}</b>  |  "
         f"➡️ Laterales: <b>{len(laterales)}</b>"),
    ]
    if max_move:
        stats.append(
            f"💥 Mayor movimiento esperado: <b>{max_move['name']}</b> ({max_move['trend_pct']:+.2f}%)"
        )
    if min_risk:
        stats.append(
            f"🛡️ Menor riesgo: <b>{min_risk['name']}</b> (IC ±{min_risk['risk_pct']:.1f}%)"
        )
    if max_vol:
        stats.append(
            f"📊 Mayor volatilidad 30d: <b>{max_vol['name']}</b> ({max_vol['vol_30d']:.1f}%)"
        )
    if max_rng:
        stats.append(
            f"↕️ Mayor rango pronosticado: <b>{max_rng['name']}</b> ({max_rng['fc_range_pct']:.1f}%)"
        )

    decisions = [
        "",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        "🎯 <b>DECISIONES SUGERIDAS</b>",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        f"✅ ACTUAR HOY:  {', '.join(act_hoy) if act_hoy else '—'}",
        f"⏳ ESPERAR:     {', '.join(esperar)  if esperar  else '—'}",
        f"⚠️ PRECAUCIÓN:  {', '.join(precauc)  if precauc  else '—'}",
    ]
    if err:
        decisions.append("")
        decisions.append(f"❌ Sin datos: {', '.join(r['name'] for r in err)}")

    # ── Ensamblar respetando límite de 4096 chars ──────────────────────────
    MAX = 4096
    messages = []

    msg1 = "\n".join(header) + "\n\n" + "\n\n".join(pair_blocks)
    if len(msg1) <= MAX:
        messages.append(msg1)
    else:
        # Partir pair_blocks en dos si es necesario
        mid = len(pair_blocks) // 2
        part_a = "\n".join(header) + "\n\n" + "\n\n".join(pair_blocks[:mid])
        part_b = "\n\n".join(pair_blocks[mid:])
        messages.append(part_a[:MAX])
        messages.append(part_b[:MAX])

    msg2 = "\n".join(stats + decisions)
    messages.append(msg2[:MAX])

    return messages


def _html_escape(text: str) -> str:
    """Escapa los caracteres especiales de HTML para contenido dinámico."""
    return (text
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;"))


def send_telegram(text: str) -> None:
    """Envía un mensaje HTML a Telegram."""
    if not BOT_TOKEN or not CHAT_ID:
        raise ValueError(
            "Faltan TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID.\n"
            "Copia .env.example a .env y completa los valores."
        )
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id":                  CHAT_ID,
        "text":                     text,
        "parse_mode":               "HTML",
        "disable_web_page_preview": True,
    }
    resp = requests.post(url, json=payload, timeout=30)
    if not resp.ok:
        print(f"  [TG ERROR] {resp.status_code}: {resp.text}")
    resp.raise_for_status()


def run_daily_report() -> None:
    """Genera y envía el reporte completo a Telegram."""
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    print(f"[{ts}] Iniciando reporte diario...")

    results = []
    for name, ticker in TICKERS.items():
        print(f"  -> {name} ({ticker})...", end=" ", flush=True)
        r = _analyze_pair(name, ticker)
        results.append(r)
        print("OK" if r["ok"] else f"ERROR: {r.get('error', '?')}")

    messages = _build_messages(results)

    for i, msg in enumerate(messages, 1):
        print(f"  Enviando mensaje {i}/{len(messages)} ({len(msg)} chars)...")
        send_telegram(msg)

    print(f"[{datetime.datetime.now():%Y-%m-%d %H:%M}] Reporte enviado ({len(messages)} mensajes).")


if __name__ == "__main__":
    run_daily_report()
