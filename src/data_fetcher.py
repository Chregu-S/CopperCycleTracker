from __future__ import annotations

import io
import logging
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

from src.config import (
    CFTC_COPPER_CODE,
    CFTC_HIST_URL,
    CFTC_RAW_DIR,
    CFTC_YEAR_URL_TEMPLATE,
    DATA_START_DATE,
    DEFAULT_CACHE_TTL_HOURS,
    FRED_SERIES,
    RAW_DIR,
    YF_TICKERS,
)

logger = logging.getLogger(__name__)

HTTP_HEADERS = {
    "User-Agent": "CopperCycleQuantSystem/1.0 (Data Pipeline; Python requests)"
}


def _ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CFTC_RAW_DIR.mkdir(parents=True, exist_ok=True)


def _is_cache_fresh(path: Path, ttl_hours: int) -> bool:
    if not path.exists():
        return False
    age_seconds = time.time() - path.stat().st_mtime
    return age_seconds < ttl_hours * 3600


def _http_get_with_retry(url: str, timeout: int = 30, retries: int = 3) -> requests.Response:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
            if resp.status_code == 404:
                return resp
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
    """Lädt tägliche OHLC + Adj Close Daten von Yahoo Finance mit Parquet-Cache."""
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
    )

    if df is None or df.empty:
        if cache_path.exists():
            logger.warning("Leere YF-Antwort für %s – nutze Fallback-Cache.", name)
            return pd.read_parquet(cache_path)
        raise ValueError(f"Keine Daten von Yahoo Finance für {ticker} erhalten.")

    # MultiIndex (Price, Ticker) bei neueren yfinance-Versionen auflösen
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"

    # Standardspalten extrahieren; falls Adj Close fehlt (z. B. Futures), Close nutzen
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
# 2. FRED Fetcher (direkter CSV-Endpoint, kein API-Key nötig)
# ---------------------------------------------------------------------------
def fetch_fred_series(
    name: str,
    series_id: str,
    force_refresh: bool = False,
    cache_ttl_hours: int = DEFAULT_CACHE_TTL_HOURS,
) -> pd.Series:
    """Lädt eine FRED-Zeitreihe als pandas Series mit DatetimeIndex."""
    _ensure_dirs()
    cache_path = RAW_DIR / f"fred_{name.lower()}.parquet"

    if not force_refresh and _is_cache_fresh(cache_path, cache_ttl_hours):
        logger.info("Lade FRED %s aus Cache.", name)
        cached = pd.read_parquet(cache_path)
        return cached.iloc[:, 0]

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    logger.info("Lade FRED %s (%s)...", name, series_id)
    resp = _http_get_with_retry(url)

    df = pd.read_csv(io.StringIO(resp.text), na_values=[".", ""])
    date_col, val_col = df.columns[0], df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col])
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")

    series = (
        df.dropna(subset=[val_col])
        .set_index(date_col)[val_col]
        .sort_index()
        .rename(name)
    )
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
# 3. CFTC Legacy Futures Only Fetcher (COMEX Copper, Code 085692)
# ---------------------------------------------------------------------------
def _parse_cftc_zip_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Extrahiert COMEX Copper (085692) aus einer CFTC Legacy Futures ZIP-Datei."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        txt_files = [f for f in zf.namelist() if f.lower().endswith((".txt", ".csv"))]
        if not txt_files:
            raise ValueError("Keine Text-/CSV-Datei im CFTC-ZIP gefunden.")
        with zf.open(txt_files[0]) as fh:
            df = pd.read_csv(fh, dtype=str, low_memory=False)

    df.columns = [c.strip() for c in df.columns]

    # Spaltennamen robust matchen (CFTC nutzt teils leicht abweichende Schreibweisen)
    col_map = {c.lower(): c for c in df.columns}
    code_col = col_map.get("cftc contract market code")
    date_col = col_map.get("as of date in form yyyy-mm-dd") or col_map.get("report_date_as_yyyy-mm-dd")
    oi_col = col_map.get("open interest (all)")
    nc_long_col = col_map.get("noncommercial positions-long (all)")
    nc_short_col = col_map.get("noncommercial positions-short (all)")
    comm_long_col = col_map.get("commercial positions-long (all)")
    comm_short_col = col_map.get("commercial positions-short (all)")

    required = [code_col, date_col, oi_col, nc_long_col, nc_short_col]
    if any(c is None for c in required):
        raise ValueError(f"Unerwartetes CFTC-Schema. Vorhandene Spalten: {list(df.columns)[:12]}")

    codes = df[code_col].astype(str).str.strip().str.zfill(6)
    copper = df.loc[codes == CFTC_COPPER_CODE].copy()

    if copper.empty:
        return pd.DataFrame()

    out = pd.DataFrame(
        {
            "report_date": pd.to_datetime(copper[date_col].str.strip(), errors="coerce"),
            "open_interest": pd.to_numeric(copper[oi_col], errors="coerce"),
            "noncomm_long": pd.to_numeric(copper[nc_long_col], errors="coerce"),
            "noncomm_short": pd.to_numeric(copper[nc_short_col], errors="coerce"),
            "comm_long": pd.to_numeric(copper[comm_long_col], errors="coerce") if comm_long_col else pd.NA,
            "comm_short": pd.to_numeric(copper[comm_short_col], errors="coerce") if comm_short_col else pd.NA,
        }
    )
    return out.dropna(subset=["report_date", "open_interest", "noncomm_long", "noncomm_short"])


def fetch_cftc_copper(
    force_refresh_current_year: bool = False,
    cache_ttl_hours: int = DEFAULT_CACHE_TTL_HOURS,
) -> pd.DataFrame:
    """
    Lädt die komplette CFTC Legacy COT Historie (1986–heute) für COMEX Copper.
    Abgeschlossene Jahre werden dauerhaft gecacht; nur das laufende Jahr wird erneuert.
    """
    _ensure_dirs()
    current_year = datetime.now(timezone.utc).year
    frames: list[pd.DataFrame] = []

    # A) Historisches Bulk-Archiv 1986–2016 (permanent gecacht)
    hist_cache = CFTC_RAW_DIR / "cftc_copper_1986_2016.parquet"
    if hist_cache.exists():
        frames.append(pd.read_parquet(hist_cache))
    else:
        logger.info("Lade CFTC Historie 1986–2016 (einmalig)...")
        resp = _http_get_with_retry(CFTC_HIST_URL, timeout=60)
        hist_df = _parse_cftc_zip_bytes(resp.content)
        hist_df.to_parquet(hist_cache, index=False)
        frames.append(hist_df)

    # B) Einzeljahre ab 2017 bis aktuelles Jahr
    for year in range(2017, current_year + 1):
        year_cache = CFTC_RAW_DIR / f"cftc_copper_{year}.parquet"
        is_current = year == current_year

        if year_cache.exists():
            if not is_current:
                frames.append(pd.read_parquet(year_cache))
                continue
            if not force_refresh_current_year and _is_cache_fresh(year_cache, cache_ttl_hours):
                frames.append(pd.read_parquet(year_cache))
                continue

        url = CFTC_YEAR_URL_TEMPLATE.format(year=year)
        logger.info("Lade CFTC Jahr %d...", year)
        resp = _http_get_with_retry(url, timeout=45)

        if resp.status_code == 404:
            logger.warning("CFTC-Archiv für %d noch nicht verfügbar (404) – übersprungen.", year)
            if year_cache.exists():
                frames.append(pd.read_parquet(year_cache))
            continue

        year_df = _parse_cftc_zip_bytes(resp.content)
        if not year_df.empty:
            year_df.to_parquet(year_cache, index=False)
            frames.append(year_df)

    if not frames:
        raise RuntimeError("Keine CFTC-Daten geladen.")

    combined = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["report_date"], keep="last")
        .sort_values("report_date")
        .reset_index(drop=True)
    )
    combined["cot_net_spec_oi"] = (
        (combined["noncomm_long"] - combined["noncomm_short"]) / combined["open_interest"]
    )
    return combined
