from pathlib import Path

# Verzeichnisse
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CFTC_RAW_DIR = RAW_DIR / "cftc"
PROCESSED_DIR = DATA_DIR / "processed"

# Ausgabedateien
DAILY_PARQUET = PROCESSED_DIR / "daily_prices.parquet"
WEEKLY_PARQUET = PROCESSED_DIR / "master_weekly.parquet"
STATE_FILE = PROCESSED_DIR / "state.json"

# Zeitraum (Warm-up ab 1995 für 5J-Rolling-Fenster ab 2001)
DATA_START_DATE = "1995-01-01"
BACKTEST_START_DATE = "2001-01-01"

# Cache-Gültigkeit (Stunden) für laufende Datenreihen
DEFAULT_CACHE_TTL_HOURS = 12

# Yahoo Finance Ticker
YF_TICKERS = {
    "COPX": "COPX",     # Global X Copper Miners ETF (ab 04/2010)
    "FCX": "FCX",       # Freeport-McMoRan (ab 07/1995)
    "SCCO": "SCCO",     # Southern Copper (ab 01/1996)
    "HG": "HG=F",       # COMEX Copper Front-Month Futures (ab 08/2000)
    "GC": "GC=F",       # COMEX Gold Front-Month Futures (ab 08/2000)
    "SPY": "SPY",       # S&P 500 ETF (ab 01/1993)
}

# FRED Serien (direkter CSV-Download ohne API-Key)
FRED_SERIES = {
    "CPIAUCNS": "CPIAUCNS",         # US CPI All Urban Consumers, NSA (unrevidiert)
    "PCOPPUSDM": "PCOPPUSDM",       # Global Price of Copper (USD/metric ton, Warm-up)
    "HY_OAS": "BAMLH0A0HYM2",       # ICE BofA US High Yield OAS (täglich)
}

# Konvertierung: 1 metrische Tonne = 2204.62262185 lbs
METRIC_TON_TO_LBS = 2204.62262185

# CFTC Legacy Futures Only (COMEX Copper)
CFTC_COPPER_CODE = "085692"
CFTC_HIST_URL = "https://www.cftc.gov/files/dea/history/deacot1986_2016.zip"
CFTC_YEAR_URL_TEMPLATE = "https://www.cftc.gov/files/dea/history/deacot{year}.zip"

# Point-in-Time Publication Lags (Kalendertage / Handelstage)
# WICHTIG: Monatliche FRED-Serien sind auf den 1. des Monats datiert.
# Der Lag wird daher auf das MONATSENDE addiert (nicht auf den 1.!).
PUBLICATION_LAGS = {
    "CPIAUCNS_DAYS_AFTER_MONTH_END": 20,    # Release Mitte Folgemonat -> konservativ +20d
    "PCOPPUSDM_DAYS_AFTER_MONTH_END": 45,   # IMF/FRED Monatsmittel -> konservativ +45d
    "HY_OAS_TRADING_DAYS": 1,               # T+1 Veröffentlichung
    "CFTC_COT_CALENDAR_DAYS": 3,            # Stichtag Dienstag -> Release Freitag 15:30 ET
}

# Standard-Rolling-Fenster (Wochen) für Vorberechnung im Master-Dataset
PERCENTILE_WINDOWS_WEEKS = {
    "3y": 156,
    "5y": 260,
    "7y": 364,
}
SMA_WINDOWS_WEEKS = [15, 20, 25, 30, 40]
