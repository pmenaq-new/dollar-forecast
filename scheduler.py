# -*- coding: utf-8 -*-
"""
Programador del reporte diario de Dollar Forecast → Telegram.

Uso:
    python scheduler.py           # corre en segundo plano, envía cada mañana
    python scheduler.py --now     # envía el reporte inmediatamente y sale

Variables de entorno (.env):
    REPORT_HOUR    — hora de envío  (default: 8)
    REPORT_MINUTE  — minuto         (default: 0)
    REPORT_TZ      — zona horaria   (default: America/Santiago)
"""

import os
import sys
import datetime
from dotenv import load_dotenv
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from telegram_reporter import run_daily_report

load_dotenv()

HOUR   = int(os.getenv("REPORT_HOUR",   "8"))
MINUTE = int(os.getenv("REPORT_MINUTE", "0"))
TZ     = os.getenv("REPORT_TZ", "America/Santiago")


def _banner():
    print("=" * 55)
    print("  Dollar Forecast — Programador de Reporte Diario")
    print("=" * 55)
    print(f"  Zona horaria : {TZ}")
    print(f"  Hora de envío: {HOUR:02d}:{MINUTE:02d}")
    print("-" * 55)
    print("  Ctrl+C para detener el scheduler")
    print("=" * 55)


def main():
    # Modo inmediato para prueba: python scheduler.py --now
    if "--now" in sys.argv:
        print("Modo --now: enviando reporte inmediatamente...")
        run_daily_report()
        return

    _banner()

    scheduler = BlockingScheduler(timezone=TZ)
    scheduler.add_job(
        run_daily_report,
        trigger=CronTrigger(hour=HOUR, minute=MINUTE, timezone=TZ),
        id="daily_report",
        name="Reporte Diario Dollar Forecast",
        misfire_grace_time=3600,   # ejecutar aunque llegue hasta 1h tarde
        coalesce=True,             # no acumular ejecuciones perdidas
    )

    # Calcular y mostrar próxima ejecución
    job = scheduler.get_job("daily_report")
    if job:
        next_run = CronTrigger(hour=HOUR, minute=MINUTE, timezone=TZ).get_next_fire_time(
            None, datetime.datetime.now(datetime.timezone.utc)
        )
        if next_run:
            print(f"  Próxima ejecución: {next_run.strftime('%Y-%m-%d %H:%M %Z')}")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        print("\nScheduler detenido.")


if __name__ == "__main__":
    main()
