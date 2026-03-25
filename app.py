# -*- coding: utf-8 -*-
"""
Dollar Forecast – Interfaz interactiva Tkinter
  • Selector de método de pronóstico (ARIMA, ETS, Lineal, SMA)
  • Horizonte configurable (1–30 días hábiles)
  • Planificador de compra/venta con señal y P&L estimado
  • Auto-refresh cada 60 segundos (hilo separado)
"""

import io
import sys
import threading
import datetime
import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import pandas as pd
import numpy as np

from data_fetcher import fetch_exchange_rate
from forecaster   import forecast as run_forecast, METHODS
from strategy     import analyze, StrategyResult

# ── Tema visual ────────────────────────────────────────────────────────────
BG        = "#1e1e2e"
BG2       = "#2a2a3d"
BG3       = "#313145"
ACCENT    = "#7c6af7"
GREEN     = "#50fa7b"
RED       = "#ff5555"
YELLOW    = "#f1fa8c"
ORANGE    = "#ffb86c"
CYAN      = "#8be9fd"
FG        = "#cdd6f4"
FG_DIM    = "#6c7086"

F_MAIN  = ("Segoe UI", 10)
F_BOLD  = ("Segoe UI", 10, "bold")
F_BIG   = ("Segoe UI", 20, "bold")
F_SM    = ("Segoe UI", 9)
F_MONO  = ("Consolas", 9)
F_TITLE = ("Segoe UI", 13, "bold")

REFRESH_MS   = 60_000
HISTORY_DAYS = 90

TICKERS = {
    "USD -> ARS (oficial)": "USDARS=X",
    "EUR -> USD":           "EURUSD=X",
    "USD -> BRL":           "USDBRL=X",
    "USD -> CLP":           "USDCLP=X",
    "Indice Dolar (DXY)":   "DX-Y.NYB",
    "USD -> MXN":           "USDMXN=X",
    "USD -> PEN":           "USDPEN=X",
    "USD -> COP":           "USDCOP=X",
}

METHOD_KEYS  = list(METHODS.keys())          # ['arima', 'ets', 'linear', 'sma']
METHOD_NAMES = [METHODS[k] for k in METHOD_KEYS]

SIGNAL_COLORS = {
    "ACTUAR HOY": GREEN,
    "ESPERAR":    YELLOW,
    "PRECAUCION": ORANGE,
}
RISK_COLORS = {
    "Bajo":     GREEN,
    "Moderado": YELLOW,
    "Alto":     RED,
}


# ══════════════════════════════════════════════════════════════════════════════
class DollarForecastApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Dollar Forecast  –  Analisis en tiempo real")
        self.configure(bg=BG)
        self.geometry("1340x800")
        self.minsize(1000, 650)

        # ── Variables de estado ───────────────────────────────────────────
        self._ticker_var  = tk.StringVar(value="USD -> ARS (oficial)")
        self._method_var  = tk.StringVar(value=METHOD_NAMES[0])
        self._horizon_var = tk.IntVar(value=7)
        self._status_var  = tk.StringVar(value="Iniciando...")
        self._countdown   = tk.StringVar(value="")
        self._model_var   = tk.StringVar(value="—")
        self._last_price  = tk.StringVar(value="—")

        self._loading      = False
        self._history:  pd.Series | None    = None
        self._forecast: pd.DataFrame | None = None
        self._after_id     = None
        self._countdown_id = None
        self._seconds_left = 0

        self._build_ui()
        self._start_refresh()

    # ── CONSTRUCCIÓN UI ───────────────────────────────────────────────────

    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self._build_header()
        self._build_body()
        self._build_statusbar()

    # ── Header ────────────────────────────────────────────────────────────

    def _build_header(self):
        hdr = tk.Frame(self, bg=BG2)
        hdr.grid(row=0, column=0, sticky="ew")

        # Fila 0: título + par + precio + refresh
        r0 = tk.Frame(hdr, bg=BG2, pady=7)
        r0.pack(fill="x", padx=10)

        tk.Label(r0, text="Dollar Forecast", bg=BG2, fg=ACCENT,
                 font=F_TITLE).pack(side="left", padx=(0, 20))

        tk.Label(r0, text="Par:", bg=BG2, fg=FG_DIM, font=F_SM).pack(side="left")
        cb_ticker = ttk.Combobox(r0, textvariable=self._ticker_var,
                                  values=list(TICKERS.keys()),
                                  state="readonly", width=22, font=F_MAIN)
        cb_ticker.pack(side="left", padx=(4, 16))
        cb_ticker.bind("<<ComboboxSelected>>",
                       lambda _: self._start_refresh(reset=True))

        # separador visual
        tk.Frame(r0, bg=BG3, width=1, height=28).pack(side="left", padx=8)

        tk.Label(r0, text="Metodo:", bg=BG2, fg=FG_DIM, font=F_SM).pack(side="left")
        cb_method = ttk.Combobox(r0, textvariable=self._method_var,
                                  values=METHOD_NAMES, state="readonly",
                                  width=26, font=F_MAIN)
        cb_method.pack(side="left", padx=(4, 16))
        cb_method.bind("<<ComboboxSelected>>",
                       lambda _: self._start_refresh(reset=True))

        tk.Label(r0, text="Horizonte:", bg=BG2, fg=FG_DIM, font=F_SM).pack(side="left")
        sb = tk.Spinbox(r0, from_=1, to=30, textvariable=self._horizon_var,
                        width=4, font=F_MAIN, bg=BG3, fg=FG,
                        insertbackground=FG, buttonbackground=BG3,
                        relief="flat", justify="center")
        sb.pack(side="left", padx=(4, 4))
        tk.Label(r0, text="dias hab.", bg=BG2, fg=FG_DIM, font=F_SM).pack(side="left", padx=(0, 16))
        sb.bind("<Return>",   lambda _: self._start_refresh(reset=True))
        sb.bind("<FocusOut>", lambda _: self._start_refresh(reset=True))

        tk.Frame(r0, bg=BG3, width=1, height=28).pack(side="left", padx=8)

        # Último precio
        tk.Label(r0, text="Precio actual:", bg=BG2, fg=FG_DIM,
                 font=F_SM).pack(side="left", padx=(4, 4))
        tk.Label(r0, textvariable=self._last_price, bg=BG2, fg=GREEN,
                 font=F_BIG).pack(side="left", padx=(0, 20))

        # Modelo
        tk.Label(r0, text="Modelo:", bg=BG2, fg=FG_DIM, font=F_SM).pack(side="left")
        tk.Label(r0, textvariable=self._model_var, bg=BG2, fg=YELLOW,
                 font=F_BOLD).pack(side="left", padx=(4, 0))

        # Botón actualizar
        tk.Button(r0, text="  Actualizar  ", bg=ACCENT, fg="white",
                  font=F_BOLD, relief="flat", cursor="hand2",
                  activebackground="#5a4ac0", activeforeground="white",
                  command=lambda: self._start_refresh(reset=True),
                  padx=10, pady=3).pack(side="right", padx=(0, 6))

    # ── Body ──────────────────────────────────────────────────────────────

    def _build_body(self):
        body = tk.Frame(self, bg=BG)
        body.grid(row=1, column=0, sticky="nsew", padx=8, pady=6)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=0)   # panel derecho ancho fijo
        body.rowconfigure(0, weight=1)

        self._build_chart(body)
        self._build_right_panel(body)

    def _build_chart(self, parent):
        frame = tk.Frame(parent, bg=BG)
        frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        self._fig, self._ax = plt.subplots(figsize=(9, 5))
        self._fig.patch.set_facecolor(BG)
        self._ax.set_facecolor(BG2)
        self._canvas = FigureCanvasTkAgg(self._fig, master=frame)
        self._canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        tb_frame = tk.Frame(frame, bg=BG)
        tb_frame.grid(row=1, column=0, sticky="ew")
        NavigationToolbar2Tk(self._canvas, tb_frame)

        self._overlay = tk.Label(frame, text="Cargando...",
                                  bg=BG2, fg=ACCENT,
                                  font=("Segoe UI", 14, "bold"))

    def _build_right_panel(self, parent):
        """Panel derecho con pestanas: Pronostico | Estrategia."""
        frame = tk.Frame(parent, bg=BG2, width=360)
        frame.grid(row=0, column=1, sticky="nsew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        frame.grid_propagate(False)

        style = ttk.Style()
        style.theme_use("default")
        style.configure("Dark.TNotebook",       background=BG2, borderwidth=0)
        style.configure("Dark.TNotebook.Tab",   background=BG3, foreground=FG_DIM,
                        font=F_BOLD, padding=[12, 6])
        style.map("Dark.TNotebook.Tab",
                  background=[("selected", BG2)],
                  foreground=[("selected", ACCENT)])

        nb = ttk.Notebook(frame, style="Dark.TNotebook")
        nb.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        tab_fc  = tk.Frame(nb, bg=BG2)
        tab_str = tk.Frame(nb, bg=BG2)
        nb.add(tab_fc,  text="  Pronostico  ")
        nb.add(tab_str, text="  Estrategia  ")

        self._build_tab_forecast(tab_fc)
        self._build_tab_strategy(tab_str)

    # ── Pestaña Pronóstico ────────────────────────────────────────────────

    def _build_tab_forecast(self, parent):
        parent.rowconfigure(0, weight=1)
        parent.columnconfigure(0, weight=1)

        # Tabla
        style = ttk.Style()
        style.configure("FC.Treeview",
                         background=BG3, foreground=FG,
                         fieldbackground=BG3, rowheight=26,
                         font=F_MONO, borderwidth=0)
        style.configure("FC.Treeview.Heading",
                         background=BG2, foreground=ACCENT,
                         font=F_BOLD, relief="flat")
        style.map("FC.Treeview",
                  background=[("selected", ACCENT)],
                  foreground=[("selected", "white")])

        cols = ("Fecha", "Pronos.", "Min 95%", "Max 95%")
        tree_frame = tk.Frame(parent, bg=BG2)
        tree_frame.grid(row=0, column=0, sticky="nsew", padx=6, pady=(8, 4))
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)

        self._tree = ttk.Treeview(tree_frame, columns=cols, show="headings",
                                   style="FC.Treeview")
        for col, w in zip(cols, (88, 82, 78, 78)):
            self._tree.heading(col, text=col)
            self._tree.column(col, width=w, anchor="center")

        vsb = ttk.Scrollbar(tree_frame, orient="vertical",
                             command=self._tree.yview)
        self._tree.configure(yscrollcommand=vsb.set)
        self._tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")

        # Estadísticas
        sf = tk.Frame(parent, bg=BG2)
        sf.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10))

        self._stat_labels = {}
        stats = [("min", "Minimo:"), ("max", "Maximo:"),
                 ("mean", "Promedio:"), ("var", "Variacion:")]
        for i, (key, lbl) in enumerate(stats):
            tk.Label(sf, text=lbl, bg=BG2, fg=FG_DIM,
                     font=F_SM).grid(row=i, column=0, sticky="w", pady=2)
            v = tk.Label(sf, text="—", bg=BG2, fg=FG, font=F_BOLD)
            v.grid(row=i, column=1, sticky="w", padx=8, pady=2)
            self._stat_labels[key] = v

    # ── Pestaña Estrategia ────────────────────────────────────────────────

    def _build_tab_strategy(self, parent):
        parent.columnconfigure(0, weight=1)

        # ─── Sección de inputs ─────────────────────────────────────────
        inp = tk.LabelFrame(parent, text=" Configurar operacion ",
                             bg=BG2, fg=ACCENT, font=F_BOLD,
                             relief="flat", bd=1,
                             highlightbackground=BG3, highlightthickness=1)
        inp.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        inp.columnconfigure(1, weight=1)

        # Operación
        tk.Label(inp, text="Operacion:", bg=BG2, fg=FG, font=F_SM
                 ).grid(row=0, column=0, sticky="w", padx=8, pady=(8, 4))
        op_frame = tk.Frame(inp, bg=BG2)
        op_frame.grid(row=0, column=1, sticky="w", pady=(8, 4))
        self._op_var = tk.StringVar(value="compra")
        for text, val in [("Comprar USD", "compra"), ("Vender USD", "venta")]:
            tk.Radiobutton(op_frame, text=text, variable=self._op_var,
                           value=val, bg=BG2, fg=FG, selectcolor=BG3,
                           activebackground=BG2, activeforeground=ACCENT,
                           font=F_SM).pack(side="left", padx=4)

        # Monto
        tk.Label(inp, text="Monto:", bg=BG2, fg=FG, font=F_SM
                 ).grid(row=1, column=0, sticky="w", padx=8, pady=4)
        amt_frame = tk.Frame(inp, bg=BG2)
        amt_frame.grid(row=1, column=1, sticky="w", pady=4)

        self._amount_entry = tk.Entry(amt_frame, width=14, font=F_BOLD,
                                       bg=BG3, fg=FG, insertbackground=FG,
                                       relief="flat")
        self._amount_entry.pack(side="left", padx=(0, 4))
        self._amount_entry.insert(0, "100000")

        self._currency_label = tk.Label(amt_frame, text="ARS", bg=BG2,
                                         fg=FG_DIM, font=F_SM)
        self._currency_label.pack(side="left")

        # Botón analizar
        tk.Button(inp, text="  Analizar  ", bg=ACCENT, fg="white",
                  font=F_BOLD, relief="flat", cursor="hand2",
                  activebackground="#5a4ac0", activeforeground="white",
                  command=self._run_strategy, pady=4
                  ).grid(row=2, column=0, columnspan=2, pady=(4, 10))

        # ─── Sección de resultados ─────────────────────────────────────
        res = tk.Frame(parent, bg=BG2)
        res.grid(row=1, column=0, sticky="nsew", padx=10, pady=4)
        res.columnconfigure(0, weight=1)

        # Señal principal
        self._signal_frame = tk.Frame(res, bg=BG3, pady=10)
        self._signal_frame.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self._signal_frame.columnconfigure(0, weight=1)

        self._signal_lbl = tk.Label(self._signal_frame, text="—",
                                     bg=BG3, fg=FG_DIM, font=("Segoe UI", 16, "bold"))
        self._signal_lbl.grid(row=0, column=0)

        self._signal_reason_lbl = tk.Label(self._signal_frame, text="",
                                            bg=BG3, fg=FG_DIM, font=F_SM,
                                            wraplength=300, justify="center")
        self._signal_reason_lbl.grid(row=1, column=0, padx=10)

        # Tabla de resultados clave
        tbl = tk.Frame(res, bg=BG2)
        tbl.grid(row=1, column=0, sticky="ew", pady=4)

        self._res_labels = {}
        rows = [
            ("trend",       "Tendencia:"),
            ("current",     "Precio actual:"),
            ("best_day",    "Mejor dia:"),
            ("best_price",  "Precio optimo:"),
            ("diff",        "Diferencia:"),
            ("risk",        "Riesgo IC:"),
        ]
        for i, (key, label) in enumerate(rows):
            tk.Label(tbl, text=label, bg=BG2, fg=FG_DIM,
                     font=F_SM).grid(row=i, column=0, sticky="w", pady=3, padx=4)
            v = tk.Label(tbl, text="—", bg=BG2, fg=FG, font=F_BOLD)
            v.grid(row=i, column=1, sticky="w", padx=12, pady=3)
            self._res_labels[key] = v

        # Separador
        tk.Frame(res, bg=BG3, height=1).grid(row=2, column=0, sticky="ew", pady=6)

        # P&L
        pnl = tk.Frame(res, bg=BG2)
        pnl.grid(row=3, column=0, sticky="ew")

        self._pnl_labels = {}
        for i, (key, label) in enumerate([
            ("today",  "Si operas hoy:"),
            ("best",   "Si esperas:"),
            ("extra",  "Diferencia:"),
        ]):
            tk.Label(pnl, text=label, bg=BG2, fg=FG_DIM,
                     font=F_SM).grid(row=i, column=0, sticky="w", pady=3, padx=4)
            v = tk.Label(pnl, text="—", bg=BG2, fg=FG, font=F_BOLD)
            v.grid(row=i, column=1, sticky="w", padx=12, pady=3)
            self._pnl_labels[key] = v

    def _build_statusbar(self):
        bar = tk.Frame(self, bg=BG3, pady=3)
        bar.grid(row=2, column=0, sticky="ew")
        bar.columnconfigure(1, weight=1)

        self._dot = tk.Label(bar, text="●", bg=BG3, fg=GREEN,
                              font=("Segoe UI", 12))
        self._dot.grid(row=0, column=0, padx=(10, 4))
        tk.Label(bar, textvariable=self._status_var, bg=BG3, fg=FG,
                 font=F_MONO).grid(row=0, column=1, sticky="w")
        tk.Label(bar, textvariable=self._countdown, bg=BG3, fg=FG_DIM,
                 font=F_MONO).grid(row=0, column=2, padx=16)

    # ── LÓGICA DE ACTUALIZACIÓN ───────────────────────────────────────────

    def _current_method_key(self) -> str:
        name = self._method_var.get()
        return METHOD_KEYS[METHOD_NAMES.index(name)]

    def _start_refresh(self, reset: bool = False):
        if self._after_id:
            self.after_cancel(self._after_id)
            self._after_id = None
        if self._countdown_id:
            self.after_cancel(self._countdown_id)
            self._countdown_id = None
        if self._loading and not reset:
            return
        self._set_loading(True)
        ticker = TICKERS[self._ticker_var.get()]
        method = self._current_method_key()
        days   = self._horizon_var.get()
        threading.Thread(target=self._worker,
                         args=(ticker, method, days), daemon=True).start()

    def _worker(self, ticker, method, days):
        try:
            self._set_status("Descargando datos...", "yellow")
            series = fetch_exchange_rate(ticker, years=3)
            self._set_status(f"Ajustando modelo {METHODS[method]}...", "yellow")
            fc_df, label = run_forecast(series, method=method, days=days)
            self.after(0, self._on_ready, series, fc_df, label)
        except Exception as exc:
            self.after(0, self._on_error, str(exc))

    def _on_ready(self, series, fc_df, label):
        self._history  = series
        self._forecast = fc_df
        self._model_var.set(label)
        self._last_price.set(f"{series.iloc[-1]:,.2f}")
        self._refresh_chart()
        self._refresh_table()
        self._set_loading(False)
        now = datetime.datetime.now().strftime("%H:%M:%S")
        self._set_status(f"Actualizado a las {now}  |  {label}", "green")
        self._schedule_next()

    def _on_error(self, msg):
        self._set_loading(False)
        self._set_status(f"Error: {msg}", "red")
        messagebox.showerror("Error", msg)
        self._schedule_next()

    def _schedule_next(self):
        self._seconds_left = REFRESH_MS // 1000
        self._tick_countdown()
        self._after_id = self.after(REFRESH_MS, self._start_refresh)

    def _tick_countdown(self):
        m, s = divmod(self._seconds_left, 60)
        self._countdown.set(f"Prox. actualizacion en {m:02d}:{s:02d}")
        if self._seconds_left > 0:
            self._seconds_left -= 1
            self._countdown_id = self.after(1000, self._tick_countdown)

    # ── RENDERIZADO ───────────────────────────────────────────────────────

    def _refresh_chart(self):
        series = self._history
        fc_df  = self._forecast
        recent = series.iloc[-HISTORY_DAYS:]
        ax = self._ax
        ax.clear()

        # Historia
        ax.plot(recent.index, recent.values, color=ACCENT,
                linewidth=1.8, label="Historico", zorder=3)
        ax.fill_between(recent.index, recent.values, recent.values.min(),
                        color=ACCENT, alpha=0.07)

        # Pronóstico
        fc_dates = pd.to_datetime(fc_df["date"])
        ax.plot(fc_dates, fc_df["forecast"], color=RED,
                linewidth=2.0, linestyle="--", marker="o",
                markersize=5, label="Pronostico", zorder=4)
        ax.fill_between(fc_dates, fc_df["lower_ci"], fc_df["upper_ci"],
                        color=RED, alpha=0.12, label="IC 95%")

        # Separador
        ax.axvline(recent.index[-1], color=FG_DIM,
                   linewidth=0.8, linestyle=":", zorder=2)

        # Anotaciones
        for _, row in fc_df.iterrows():
            ax.annotate(f"{row['forecast']:,.1f}",
                        xy=(pd.Timestamp(row["date"]), row["forecast"]),
                        xytext=(0, 9), textcoords="offset points",
                        fontsize=7.5, ha="center", color="#ff9999")

        # Estilo
        ax.set_facecolor(BG2)
        ax.tick_params(colors=FG_DIM, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor(BG3)
        ax.grid(axis="y", color=BG3, linewidth=0.8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
        self._fig.autofmt_xdate(rotation=28, ha="right")

        method_name = METHODS.get(self._current_method_key(), "")
        horizon = self._horizon_var.get()
        ax.set_title(
            f"{self._ticker_var.get()}  |  {method_name}  |  {horizon} dias habiles",
            color=FG, fontsize=10, fontweight="bold", pad=10)
        ax.set_ylabel("Precio cierre", color=FG_DIM, fontsize=9)
        ax.legend(facecolor=BG3, edgecolor=BG3, labelcolor=FG, fontsize=9)
        self._fig.tight_layout(pad=1.5)
        self._canvas.draw()

    def _refresh_table(self):
        df = self._forecast
        for row in self._tree.get_children():
            self._tree.delete(row)

        last_fc = None
        for i, row in df.iterrows():
            tag = "even" if i % 2 == 0 else "odd"
            self._tree.insert("", "end", tags=(tag,), values=(
                str(row["date"]),
                f"{row['forecast']:,.2f}",
                f"{row['lower_ci']:,.2f}",
                f"{row['upper_ci']:,.2f}",
            ))
            last_fc = row["forecast"]

        self._tree.tag_configure("even", background=BG3)
        self._tree.tag_configure("odd",  background=BG2)

        fc  = df["forecast"]
        var = ((last_fc - fc.iloc[0]) / fc.iloc[0]) * 100 if fc.iloc[0] else 0
        self._stat_labels["min"].config(text=f"{fc.min():,.2f}", fg=FG)
        self._stat_labels["max"].config(text=f"{fc.max():,.2f}", fg=FG)
        self._stat_labels["mean"].config(text=f"{fc.mean():,.2f}", fg=FG)
        self._stat_labels["var"].config(
            text=f"{var:+.2f}%", fg=GREEN if var >= 0 else RED)

    # ── ESTRATEGIA ────────────────────────────────────────────────────────

    def _run_strategy(self):
        if self._history is None or self._forecast is None:
            messagebox.showinfo("Sin datos",
                                "Espera a que el pronostico se cargue primero.")
            return

        try:
            amount_str = self._amount_entry.get().replace(",", "").strip()
            amount = float(amount_str) if amount_str else 0.0
        except ValueError:
            messagebox.showerror("Monto invalido", "Ingresa un numero valido.")
            return

        op = self._op_var.get()

        # Etiqueta de moneda dinámica
        ticker = TICKERS[self._ticker_var.get()]
        base_currency = "ARS" if "ARS" in ticker else \
                        "BRL" if "BRL" in ticker else \
                        "CLP" if "CLP" in ticker else \
                        "MXN" if "MXN" in ticker else \
                        "PEN" if "PEN" in ticker else \
                        "COP" if "COP" in ticker else "LOCAL"
        self._currency_label.config(
            text=base_currency if op == "compra" else "USD")

        result = analyze(self._history, self._forecast, op, amount)
        self._show_strategy_result(result, base_currency)

    def _show_strategy_result(self, r: StrategyResult, base: str):
        # Señal principal
        sig_color = SIGNAL_COLORS.get(r.signal, FG)
        self._signal_lbl.config(text=r.signal, fg=sig_color,
                                 bg=BG3)
        self._signal_reason_lbl.config(text=r.signal_reason, fg=FG_DIM)

        # Tendencia
        arrow = "▲" if r.trend_pct > 0.3 else ("▼" if r.trend_pct < -0.3 else "►")
        tc    = GREEN if r.trend_pct > 0 else (RED if r.trend_pct < 0 else YELLOW)
        self._res_labels["trend"].config(
            text=f"{arrow} {r.trend_label}  ({r.trend_pct:+.2f}%)", fg=tc)

        self._res_labels["current"].config(
            text=f"{r.current_price:,.2f}", fg=FG)
        self._res_labels["best_day"].config(
            text=str(r.best_day), fg=CYAN)
        self._res_labels["best_price"].config(
            text=f"{r.best_price:,.2f}", fg=CYAN)

        diff_color = (GREEN if r.price_diff_pct < 0 and r.operation == "compra"
                      else GREEN if r.price_diff_pct > 0 and r.operation == "venta"
                      else RED)
        self._res_labels["diff"].config(
            text=f"{r.price_diff_pct:+.2f}%", fg=diff_color)

        rc = RISK_COLORS.get(r.risk, FG)
        self._res_labels["risk"].config(
            text=f"{r.risk}  ({r.risk_pct:.1f}% IC)", fg=rc)

        # P&L
        if r.amount_in > 0:
            if r.operation == "compra":
                unit = "USD"
                self._pnl_labels["today"].config(
                    text=f"{r.amount_out_today:.4f} {unit}", fg=FG)
                self._pnl_labels["best"].config(
                    text=f"{r.amount_out_best:.4f} {unit}", fg=CYAN)
                extra_color = GREEN if r.extra > 0 else RED
                self._pnl_labels["extra"].config(
                    text=f"{r.extra:+.4f} USD", fg=extra_color)
            else:
                unit = base
                self._pnl_labels["today"].config(
                    text=f"{r.amount_out_today:,.2f} {unit}", fg=FG)
                self._pnl_labels["best"].config(
                    text=f"{r.amount_out_best:,.2f} {unit}", fg=CYAN)
                extra_color = GREEN if r.extra > 0 else RED
                self._pnl_labels["extra"].config(
                    text=f"{r.extra:+,.2f} {unit}", fg=extra_color)
        else:
            for k in self._pnl_labels:
                self._pnl_labels[k].config(text="Ingresa un monto", fg=FG_DIM)

    # ── Helpers ───────────────────────────────────────────────────────────

    def _set_loading(self, loading: bool):
        self._loading = loading
        if loading:
            self._overlay.place(relx=0.5, rely=0.5, anchor="center")
            self._dot.config(fg=YELLOW)
        else:
            self._overlay.place_forget()
            self._dot.config(fg=GREEN)

    def _set_status(self, msg: str, color: str = "green"):
        colors = {"green": GREEN, "yellow": YELLOW, "red": RED}
        self._status_var.set(msg)
        self._dot.config(fg=colors.get(color, GREEN))


# ── Entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer,
                                   encoding="utf-8", errors="replace")
    app = DollarForecastApp()
    app.mainloop()
