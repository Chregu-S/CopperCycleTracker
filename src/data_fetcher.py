from __future__ import annotations

import io
import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

from src.config import (
    CFTC_COPPER_CODE,
    CFTC_RAW_DIR,
    DATA_START_DATE,
    DEFAULT_CACHE_TTL_HOURS,
    FRED_SERIES,
    RAW_DIR,
    YF_TICKERS,
)

logger = logging.getLogger(__name__)

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,application/json,*/*;q=0.8",
}

CFTC_SODA_URL = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"


def _ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CFTC_RAW_DIR.mkdir(parents=True, exist_ok=True)


def _is_cache_fresh(path: Path, ttl_hours: int) -> bool:
    if not path.exists():
        return False
    age_seconds = time.time() - path.stat().st_mtime
    return age_seconds < ttl_hours * 3600


def _http_get_with_retry(
    url: str,
    params: dict | None = None,
    timeout: int = 30,
    retries: int = 3,
) -> requests.Response:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, headers=HTTP_HEADERS, timeout=timeout)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_err = exc
            logger.warning("HTTP-Fehler (%s) Versuch %d/%d: %s", url, attempt, retries, exc)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Download fehlgeschlagen nach {retries} Versuchen: {url}") from last_err


# ---------------------------------------------------------------------------
# 1. Yahoo Finance Fetcher
# ---------------------------------------------------------------------------
def fetch_yf_ticker(
    name: str,
    ticker: str,
    start_date: str = DATA_START_DATE,
    force_refresh: bool = False,
    cache_ttl_hours: int = DEFAULT_CACHE_TTL_HOURS,
) -> pd.DataFrame:
    _ensure_dirs()
    cache_path = RAW_DIR / f"yf_{name.lower()}.parquet"

    if not force_refresh and _is_cache_fresh(cache_path, cache_ttl_hours):
        logger.info("Lade %s aus Cache: %s", name, cache_path.name)
        return pd.read_parquet(cache_path)

    logger.info("Lade %s (%s) von Yahoo Finance...", name, ticker)
    df = yf.download(
        ticker,
        start=start_date,
        auto_adjust=False,
        progress=False,
        actions=False,
        threads=False,
        timeout=20,
    )

    if df is None or df.empty:
        if cache_path.exists():
            return pd.read_parquet(cache_path)
        raise ValueError(f"Keine Daten von Yahoo Finance für {ticker} erhalten.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"

    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]

    keep_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    df = df[[c for c in keep_cols if c in df.columns]].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna(subset=["Close", "Adj Close"])

    df.to_parquet(cache_path)
    return df


def fetch_all_yf(
    force_refresh: bool = False,
    cache_ttl_hours: int = DEFAULT_CACHE_TTL_HOURS,
) -> dict[str, pd.DataFrame]:
    return {
        name: fetch_yf_ticker(name, ticker, force_refresh=force_refresh, cache_ttl_hours=cache_ttl_hours)
        for name, ticker in YF_TICKERS.items()
    }


# ---------------------------------------------------------------------------
# 2. FRED Fetcher (Official API falls FRED_API_KEY gesetzt, sonst CSV-Fallback)
# ---------------------------------------------------------------------------
def fetch_fred_series(
    name: str,
    series_id: str,
    force_refresh: bool = False,
    cache_ttl_hours: int = DEFAULT_CACHE_TTL_HOURS,
) -> pd.Series:
    _ensure_dirs()
    cache_path = RAW_DIR / f"fred_{name.lower()}.parquet"

    if not force_refresh and _is_cache_fresh(cache_path, cache_ttl_hours):
        logger.info("Lade FRED %s aus Cache.", name)
        return pd.read_parquet(cache_path).iloc[:, 0]

    api_key = os.getenv("FRED_API_KEY", "").strip()

    if api_key:
        logger.info("Lade FRED %s (%s) über offizielle API...", name, series_id)
        params = {
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "observation_start": DATA_START_DATE,
        }
        resp = _http_get_with_retry(FRED_API_URL, params=params, timeout=30)
        obs = resp.json().get("observations", [])
        df = pd.DataFrame(obs)[["date", "value"]]
        df["date"] = pd.to_datetime(df["date"])
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        series = df.dropna(subset=["value"]).set_index("date")["value"].sort_index().rename(name)
    else:
        logger.info("Lade FRED %s (%s) über CSV-Endpoint...", name, series_id)
        url = "https://fred.stlouisfed.org/graph/fredgraph.csv"
        resp = _http_get_with_retry(
            url,
            params={"id": series_id, "cosd": DATA_START_DATE},
            timeout=35,
        )
        df = pd.read_csv(io.StringIO(resp.text), na_values=[".", ""])
        date_col, val_col = df.columns[0], df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col])
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        series = df.dropna(subset=[val_col]).set_index(date_col)[val_col].sort_index().rename(name)

    series.index.name = "date"
    series = series[~series.index.duplicated(keep="last")]
    series.to_frame().to_parquet(cache_path)
    return series


def fetch_all_fred(
    force_refresh: bool = False,
    cache_ttl_hours: int = DEFAULT_CACHE_TTL_HOURS,
) -> dict[str, pd.Series]:
    return {
        name: fetch_fred_series(name, sid, force_refresh=force_refresh, cache_ttl_hours=cache_ttl_hours)
        for name, sid in FRED_SERIES.items()
    }


# ---------------------------------------------------------------------------
# 3. CFTC Legacy Futures Only Fetcher via Public Reporting SODA API
# ---------------------------------------------------------------------------
def fetch_cftc_copper(
    force_refresh_current_year: bool = False,
    cache_ttl_hours: int = DEFAULT_CACHE_TTL_HOURS,
) -> pd.DataFrame:
    _ensure_dirs()
    cache_path = CFTC_RAW_DIR / "cftc_copper_legacy.parquet"

    if not force_refresh_current_year and _is_cache_fresh(cache_path, cache_ttl_hours):
        logger.info("Lade CFTC Copper aus Cache.")
        return pd.read_parquet(cache_path)

    logger.info("Lade CFTC Copper (Code %s) über Public Reporting API...", CFTC_COPPER_CODE)
    code_no_zero = CFTC_COPPER_CODE.lstrip("0")
    params = {
        "$select": (
            "report_date_as_yyyy_mm_dd,"
            "open_interest_all,"
            "noncomm_positions_long_all,"
            "noncomm_positions_short_all,"
            "comm_positions_long_all,"
            "comm_positions_short_all"
        ),
        "$where": (
            f"cftc_contract_market_code='{CFTC_COPPER_CODE}' "
            f"OR cftc_contract_market_code='{code_no_zero}'"
        ),
        "$order": "report_date_as_yyyy_mm_dd ASC",
        "$limit": 5000,
    }

    resp = _http_get_with_retry(CFTC_SODA_URL, params=params, timeout=30)
    records = resp.json()
    if not records:
        if cache_path.exists():
            return pd.read_parquet(cache_path)
        raise RuntimeError("Keine CFTC-Daten über die Public Reporting API erhalten.")

    raw_df = pd.DataFrame(records)
    out = pd.DataFrame(
        {
            "report_date": pd.to_datetime(raw_df["report_date_as_yyyy_mm_dd"], errors="coerce"),
            "open_interest": pd.to_numeric(raw_df["open_interest_all"], errors="coerce"),
            "noncomm_long": pd.to_numeric(raw_df["noncomm_positions_long_all"], errors="coerce"),
            "noncomm_short": pd.to_numeric(raw_df["noncomm_positions_short_all"], errors="coerce"),
            "comm_long": pd.to_numeric(raw_df.get("comm_positions_long_all"), errors="coerce"),
            "comm_short": pd.to_numeric(raw_df.get("comm_positions_short_all"), errors="coerce"),
        }
    )

    combined = (
        out.dropna(subset=["report_date", "open_interest", "noncomm_long", "noncomm_short"])
        .drop_duplicates(subset=["report_date"], keep="last")
        .sort_values("report_date")
        .reset_index(drop=True)
    )
    combined["cot_net_spec_oi"] = (
        (combined["noncomm_long"] - combined["noncomm_short"]) / combined["open_interest"]
    )

    combined.to_parquet(cache_path, index=False)
    return combined
