from __future__ import annotations

import logging
import os
import requests

logger = logging.getLogger(__name__)

STATUS_META = {
    "BUY_SIGNAL": ("🟢", "BUY SIGNAL – Einstieg prüfen (Montag Open)"),
    "EXIT_SIGNAL": ("🔴", "EXIT SIGNAL – Ausstieg prüfen (Montag Open)"),
    "WATCHLIST": ("🟠", "WATCHLIST – Stufe 1 aktiv (Günstiges Regime)"),
    "INVESTED": ("🔵", "INVESTED – Position läuft weiter"),
    "NEUTRAL": ("⚪", "NEUTRAL – Kein Zyklus-Setup aktiv"),
}


def format_signal_message(
    curr: dict,
    prev_status: str | None,
    threshold: float,
    is_initial: bool = False,
) -> str:
    """Erstellt eine kompakte, klare HTML-Telegram-Nachricht."""
    status = curr["status"]
    emoji, headline = STATUS_META.get(status, ("ℹ️", status))

    if is_initial:
        transition = f"Initialer System-Check: <b>{status}</b>"
    elif prev_status and prev_status != status:
        transition = f"Statuswechsel: <code>{prev_status}</code> → <b>{status}</b>"
    else:
        transition = f"Status (Manueller Check): <b>{status}</b>"

    exit_line = ""
    if status == "EXIT_SIGNAL" and curr.get("exit_reason"):
        exit_line = f"\n<b>Exit-Grund:</b> <code>{curr['exit_reason']}</code>"

    def _pct(val: float | None) -> str:
        return "–" if val is None else f"{val * 100:.1f}%"

    return (
        f"{emoji} <b>Copper Cycle Tracker (V2.1)</b>\n"
        f"{headline}\n"
        f"{transition}{exit_line}\n\n"
        f"<b>Woche (abgeschlossen):</b> <code>{curr['week_end']}</code>\n"
        f"<b>COPX Close:</b> ${curr['miner_close']:.2f} | "
        f"<b>Kupfer (HG=F):</b> ${curr['copper_price']:.2f}/lb\n\n"
        f"<b>Stufe 1 – Regime (Schwelle ≤ {int(threshold * 100)}%):</b>\n"
        f"• Ø Regime-Score: <b>{_pct(curr['regime_score'])}</b>\n"
        f"• Real Copper (5J): {_pct(curr['real_copper_pct_5y'])}\n"
        f"• Copper/Gold (5J): {_pct(curr['copper_to_gold_pct_5y'])}\n"
        f"• CFTC COT (3J): {_pct(curr['cot_pct_3y'])}\n\n"
        f"<b>Stufe 2 – Trend-Trigger (20W SMA):</b>\n"
        f"• Trigger erfüllt: {'✅ Ja' if curr['stage2_ok'] else '❌ Nein'}\n\n"
        f"<i>Daten-Frische: Handelstag {curr['last_trade_date']} | "
        f"COT {curr['cot_report_date']} | CPI {curr['cpi_obs_date']}</i>"
    )


def send_telegram_message(text: str) -> bool:
    """Versendet eine Nachricht über TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    if not token or not chat_id:
        logger.warning("TELEGRAM_BOT_TOKEN oder TELEGRAM_CHAT_ID nicht gesetzt – Nachricht nur im Log.")
        logger.info("Telegram-Vorschau:\n%s", text)
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    resp = requests.post(url, json=payload, timeout=20)
    resp.raise_for_status()
    logger.info("Telegram-Nachricht erfolgreich gesendet.")
    return True
