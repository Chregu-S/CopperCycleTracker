from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BACKTEST_START_DATE, STATE_FILE
from src.notifier import format_signal_message, send_telegram_message
from src.pipeline import run_data_pipeline
from src.strategy import StrategyConfig, run_backtest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("run_weekly_signal")

# Eingefrorene V2.1-Produktionsparameter (Mitte des Stabilitäts-Plateaus)
# Tipp: Falls du die aktivere Variante (0.35) bevorzugst, hier auf 0.35 ändern.
LIVE_CONFIG = StrategyConfig(
    pillar_set="v2_copper_gold",
    pct_window_core="5y",
    pct_window_cot="3y",
    regime_mode="average",
    regime_threshold=0.30,
    grace_weeks=8,
    entry_sma_weeks=20,
    require_sma_rising=True,
    require_copper_confirm=True,
    require_rs_confirm=False,
    overheat_copper_pct=0.80,
    overheat_cot_pct=0.85,
    overheat_exit_sma_weeks=20,
    trend_exit_sma_weeks=40,
    min_hold_weeks=13,
    use_stop_loss=False,
    cost_bps_per_side=15.0,
)

# Übergänge, die keinen neuen Handlungsbedarf auslösen (Anti-Spam)
SILENT_TRANSITIONS = {
    ("BUY_SIGNAL", "INVESTED"),
    ("EXIT_SIGNAL", "NEUTRAL"),
}


def verify_pit(weekly: pd.DataFrame) -> None:
    bt = weekly.loc[BACKTEST_START_DATE:]
    assert (bt["cpi_avail_date"] <= bt.index).all(), "LOOK-AHEAD: CPI vor Release!"
    cot_valid = bt.dropna(subset=["cot_avail_date"])
    assert (cot_valid["cot_avail_date"] <= cot_valid.index).all(), "LOOK-AHEAD: COT vor Freitag-Release!"
    exec_valid = bt.dropna(subset=["exec_date"])
    assert (exec_valid["exec_date"] > exec_valid.index).all(), "SAME-BAR: Execution nicht nach week_end!"
    logger.info("PIT-Integritätscheck BESTANDEN.")


def _load_state() -> dict | None:
    if not STATE_FILE.exists():
        return None
    with STATE_FILE.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with STATE_FILE.open("w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, ensure_ascii=False)
    logger.info("State gespeichert: %s", STATE_FILE)


def _safe_float(val) -> float | None:
    return None if pd.isna(val) else round(float(val), 4)


def _safe_date(val, fmt: str = "%Y-%m-%d") -> str:
    return "–" if pd.isna(val) else pd.to_datetime(val).strftime(fmt)


def should_notify(
    prev_state: dict | None,
    curr_state: dict,
    force_notify: bool,
) -> tuple[bool, bool]:
    """Gibt (send_alert, is_initial) zurück."""
    if force_notify:
        return True, prev_state is None
    if prev_state is None:
        return True, True

    prev_week = prev_state.get("week_end")
    prev_status = prev_state.get("status")
    curr_week = curr_state["week_end"]
    curr_status = curr_state["status"]

    # Gleiche Woche bereits ausgewertet -> kein doppelter Alert
    if prev_week == curr_week and prev_status == curr_status:
        return False, False

    if prev_status == curr_status:
        return False, False

    if (prev_status, curr_status) in SILENT_TRANSITIONS:
        logger.info("Übergang %s -> %s als lautlos markiert (kein Spam).", prev_status, curr_status)
        return False, False

    return True, False


def main() -> None:
    parser = argparse.ArgumentParser(description="Wöchentlicher Copper-Cycle Signal-Check & Telegram-Alert.")
    parser.add_argument("--force-notify", action="store_true", help="Sendet Telegram-Status unabhängig vom Wechsel.")
    parser.add_argument("--no-refresh", action="store_true", help="Nutzt lokale Cache-Daten statt neu zu laden.")
    args = parser.parse_args()

    _, weekly = run_data_pipeline(force_refresh=not args.no_refresh)
    verify_pit(weekly)

    bt_df, _ = run_backtest(
        weekly,
        LIVE_CONFIG,
        start_date=BACKTEST_START_DATE,
        only_complete_weeks=True,
    )
    latest = bt_df.iloc[-1]
    week_end_str = bt_df.index[-1].strftime("%Y-%m-%d")

    curr_state = {
        "week_end": week_end_str,
        "status": str(latest["status"]),
        "exit_reason": str(latest["exit_reason"]) if latest["exit_reason"] else "",
        "target_pos": int(latest["target_pos"]),
        "stage1_active": bool(latest["stage1_active"]),
        "stage2_ok": bool(latest["stage2_ok"]),
        "regime_score": _safe_float(latest["regime_score"]),
        "real_copper_pct_5y": _safe_float(latest["real_copper_pct_5y"]),
        "copper_to_gold_pct_5y": _safe_float(latest["copper_to_gold_pct_5y"]),
        "cot_pct_3y": _safe_float(latest["cot_pct_3y"]),
        "miner_close": round(float(latest["miner_close"]), 2),
        "copper_price": round(float(latest["copper_price"]), 2),
        "last_trade_date": _safe_date(latest["last_trade_date"]),
        "cot_report_date": _safe_date(latest["cot_report_date"]),
        "cpi_obs_date": _safe_date(latest["cpi_obs_date"], fmt="%Y-%m"),
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    prev_state = _load_state()
    prev_status = prev_state.get("status") if prev_state else None
    send_alert, is_initial = should_notify(prev_state, curr_state, args.force_notify)

    logger.info(
        "Woche %s | Vorher=%s | Jetzt=%s | Score=%.1f%% | Alert=%s",
        week_end_str,
        prev_status,
        curr_state["status"],
        (curr_state["regime_score"] or 0.0) * 100,
        send_alert,
    )

    if send_alert:
        msg = format_signal_message(
            curr=curr_state,
            prev_status=prev_status,
            threshold=LIVE_CONFIG.regime_threshold,
            is_initial=is_initial,
        )
        send_telegram_message(msg)

    _save_state(curr_state)


if __name__ == "__main__":
    main()
