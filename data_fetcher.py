"""Descarga datos históricos del tipo de cambio desde Yahoo Finance.

Estrategia de caché:
  - Los datos históricos se persisten en una base SQLite local (cache.db).
  - Al llamar fetch_exchange_rate(), se consulta qué fechas ya existen y solo
    se descarga desde el último dato guardado hasta hoy.
  - La escritura usa INSERT OR IGNORE para evitar duplicados a nivel SQL.
"""

import datetime
import sqlite3
import pathlib
from typing import Optional

import yfinance as yf
import pandas as pd

# Ruta del archivo SQLite (junto al propio módulo)
_DB_PATH = pathlib.Path(__file__).parent / "cache.db"


# ---------------------------------------------------------------------------
# Capa de acceso a datos — SQLite (sin ORM, SQL directo)
# ---------------------------------------------------------------------------

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")   # escrituras concurrentes seguras
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _ensure_table(conn: sqlite3.Connection, ticker: str) -> None:
    """Crea la tabla para el ticker si no existe."""
    # Nombre de tabla seguro: reemplaza caracteres no alfanuméricos
    table = _table_name(ticker)
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS "{table}" (
            date  TEXT PRIMARY KEY,   -- ISO-8601: YYYY-MM-DD
            close REAL NOT NULL
        )
    """)
    conn.commit()


def _table_name(ticker: str) -> str:
    """Convierte el ticker en un nombre de tabla válido para SQLite."""
    return "t_" + "".join(c if c.isalnum() else "_" for c in ticker)


def _last_date(conn: sqlite3.Connection, ticker: str) -> Optional[datetime.date]:
    """Devuelve la fecha más reciente almacenada, o None si no hay datos."""
    table = _table_name(ticker)
    row = conn.execute(f'SELECT MAX(date) FROM "{table}"').fetchone()
    if row and row[0]:
        return datetime.date.fromisoformat(row[0])
    return None


def _insert_series(conn: sqlite3.Connection, ticker: str, series: pd.Series) -> int:
    """Inserta filas nuevas; ignora las que ya existen. Devuelve filas insertadas."""
    table = _table_name(ticker)
    rows = [
        (d.date().isoformat() if hasattr(d, "date") else str(d)[:10], float(v))
        for d, v in series.items()
    ]
    cur = conn.executemany(
        f'INSERT OR IGNORE INTO "{table}" (date, close) VALUES (?, ?)', rows
    )
    conn.commit()
    return cur.rowcount


def _load_from_db(conn: sqlite3.Connection, ticker: str, since: datetime.date) -> pd.Series:
    """Carga todas las filas desde *since* en adelante."""
    table = _table_name(ticker)
    rows = conn.execute(
        f'SELECT date, close FROM "{table}" WHERE date >= ? ORDER BY date',
        (since.isoformat(),),
    ).fetchall()
    if not rows:
        return pd.Series(dtype=float, name=ticker)
    dates, closes = zip(*rows)
    idx = pd.to_datetime(list(dates))
    return pd.Series(list(closes), index=idx, name=ticker, dtype=float)


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------

def fetch_exchange_rate(ticker: str, years: int = 3) -> pd.Series:
    """
    Devuelve el precio de cierre diario del ticker pedido.

    1. Abre (o crea) cache.db.
    2. Determina qué fechas faltan.
    3. Descarga *solo* los datos nuevos desde Yahoo Finance.
    4. Guarda los datos nuevos en SQLite.
    5. Devuelve la serie completa desde (hoy - years) hasta hoy.

    Returns
    -------
    pd.Series con índice DatetimeIndex y valores float (precio de cierre).
    """
    today   = datetime.date.today()
    cutoff  = today - datetime.timedelta(days=years * 365)

    with _get_conn() as conn:
        _ensure_table(conn, ticker)
        last = _last_date(conn, ticker)

        # ---- determinar rango a descargar ----
        if last is None:
            # Sin datos previos: descarga histórica completa
            fetch_start = cutoff
            print(f"[data] Caché vacía para {ticker}. Descargando histórico completo ...")
        else:
            # Hay datos: descarga solo desde el día siguiente al último guardado
            fetch_start = last + datetime.timedelta(days=1)
            if fetch_start > today:
                print(f"[data] {ticker}: caché al día ({last}). Sin descargas.")
                return _load_from_db(conn, ticker, cutoff)
            print(f"[data] {ticker}: ultimo dato {last}. Descargando {fetch_start} -> {today} ...")

        # ---- descarga incremental ----
        raw = yf.download(
            ticker,
            start=fetch_start.isoformat(),
            end=(today + datetime.timedelta(days=1)).isoformat(),  # end es exclusivo
            progress=False,
            auto_adjust=True,
        )

        if raw.empty:
            if last is None:
                raise ValueError(
                    f"No se recibieron datos para '{ticker}'. "
                    "Verifica el ticker o tu conexión a Internet."
                )
            print(f"[data] Sin datos nuevos para {ticker} (mercado cerrado o fin de semana).")
        else:
            new_series = raw["Close"].squeeze().dropna()
            inserted = _insert_series(conn, ticker, new_series)
            print(f"[data] {inserted} filas nuevas guardadas en caché.")

        # ---- devolver serie completa desde el cutoff ----
        series = _load_from_db(conn, ticker, cutoff)

    if series.empty:
        raise ValueError(
            f"No hay datos para '{ticker}' desde {cutoff}. "
            "Verifica el ticker o tu conexión a Internet."
        )

    print(f"[data] {len(series)} observaciones totales (caché + nuevas).")
    return series
