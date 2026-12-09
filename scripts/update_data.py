import argparse
import logging
import sys
from pathlib import Path

# Repo-Root in sys.path aufnehmen
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BACKTEST_START_DATE
from src.pipeline import run_data_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("update_data")


def verify_point_in_time_integrity(weekly) -> None:
    """Prüft harte Point-in-Time-Regeln auf dem fertigen Weekly-Dataset."""
    bt = weekly.loc[BACKTEST_START_DATE:]

    # 1. CPI darf niemals vor seinem Available-Date sichtbar sein
    cpi_ok = (bt["cpi_avail_date"] <= bt.index).all()
    assert cpi_ok, "LOOK-AHEAD VIOLATION: CPI vor Veröffentlichungsdatum gemappt!"

    # 2. CFTC COT darf niemals vor seinem Available-Date (Freitag) sichtbar sein
    cot_valid = bt.dropna(subset=["cot_avail_date"])
    cot_ok = (cot_valid["cot_avail_date"] <= cot_valid.index).all()
    assert cot_ok, "LOOK-AHEAD VIOLATION: CFTC COT vor Freitag-Release gemappt!"

    # 3. Execution-Datum muss strikt nach dem Signal-Freitag liegen
    exec_valid = bt.dropna(subset=["exec_date"])
    exec_ok = (exec_valid["exec_date"] > exec_valid.index).all()
    assert exec_ok, "SAME-BAR VIOLATION: Execution liegt nicht strikt nach week_end!"

    # 4. Vollständigkeit der Kern-Perzentile ab BACKTEST_START_DATE prüfen
    core_cols = ["real_copper_pct_5y", "miners_to_copper_pct_5y", "cot_pct_3y"]
    missing = bt[core_cols].isna().sum().to_dict()
    logger.info("PIT-Integritätscheck BESTANDEN. Fehlende Werte ab %s: %s", BACKTEST_START_DATE, missing)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aktualisiert die Copper-Cycle-Datenpipeline.")
    parser.add_argument("--force", action="store_true", help="Ignoriert lokalen Cache und lädt Daten neu.")
    args = parser.parse_args()

    _, weekly = run_data_pipeline(force_refresh=args.force)
    verify_point_in_time_integrity(weekly)

    latest = weekly.iloc[-1]
    logger.info(
        "Letzter Stand (%s) | Proxy=%s (%.2f) | RealCu 5J=%.1f%% | Miner/Cu 5J=%.1f%% | COT 3J=%.1f%%",
        weekly.index[-1].date(),
        latest["proxy_source"],
        latest["miner_close"],
        latest["real_copper_pct_5y"] * 100,
        latest["miners_to_copper_pct_5y"] * 100,
        latest["cot_pct_3y"] * 100,
    )


if __name__ == "__main__":
    main()
