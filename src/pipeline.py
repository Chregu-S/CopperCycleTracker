from __future__ import annotations

import logging
import numpy as np
import pandas as pd

from src.config import (
    DAILY_PARQUET,
    METRIC_TON_TO_LBS,
    PERCENTILE_WINDOWS_WEEKS,
    PROCESSED_DIR,
    PUBLICATION_LAGS,
    SMA_WINDOWS_WEEKS,
    WEEKLY_PARQUET,
)
from src.data_fetcher import fetch_all_fred, fetch_all_yf, fetch_cftc_copper

logger = logging.getLogger(__name__)


def _normalize_dt_index(obj: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Normiert DatetimeIndex einheitlich auf tz-naive datetime64[ns]."""
    out = obj.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.astype("datetime64[ns]")
    return out


def _to_dt_ns(series: pd.Series) -> pd.Series:
    """Normiert eine Datums-Series einheitlich auf tz-naive datetime64[ns]."""
    s = pd.to_datetime(series)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_localize(None)
    return s.astype("datetime64[ns]")


def _adj_open(df: pd.DataFrame) -> pd.Series:
    """Berechnet split- und dividendenbereinigte Open-Kurse."""
    adj_factor = df["Adj Close"] / df["Close"]
    return df["Open"] * adj_factor


def build_spliced_miner_proxy(
    copx: pd.DataFrame,
    fcx: pd.DataFrame,
    scco: pd.DataFrame,
) -> pd.DataFrame:
    """
    Konstruiert einen durchgehenden Total-Return-Index für Kupferminen:
    - Vor COPX-Auflage: 50/50 quartalsweise rebalancierter Basket (FCX, SCCO)
    - Ab COPX-Auflage: 100% COPX (Adj Close & Adj Open)
    """
    basket_close = pd.concat(
        [fcx["Adj Close"].rename("FCX"), scco["Adj Close"].rename("SCCO")],
        axis=1,
    ).dropna()

    basket_open = pd.concat(
        [_adj_open(fcx).rename("FCX"), _adj_open(scco).rename("SCCO")],
        axis=1,
    ).reindex(basket_close.index).ffill()

    dates = basket_close.index
    quarters = dates.to_period("Q")

    w_fcx, w_scco = 0.5, 0.5
    idx_close = np.empty(len(dates), dtype=float)
    idx_open = np.empty(len(dates), dtype=float)
    idx_close[0] = 100.0
    idx_open[0] = 100.0

    fcx_c = basket_close["FCX"].to_numpy()
    scco_c = basket_close["SCCO"].to_numpy()
    fcx_o = basket_open["FCX"].to_numpy()
    scco_o = basket_open["SCCO"].to_numpy()

    for i in range(1, len(dates)):
        if quarters[i] != quarters[i - 1]:
            w_fcx, w_scco = 0.5, 0.5

        r_fcx_o = fcx_o[i] / fcx_c[i - 1] - 1.0
        r_scco_o = scco_o[i] / scco_c[i - 1] - 1.0
        idx_open[i] = idx_close[i - 1] * (1.0 + w_fcx * r_fcx_o + w_scco * r_scco_o)

        r_fcx = fcx_c[i] / fcx_c[i - 1] - 1.0
        r_scco = scco_c[i] / scco_c[i - 1] - 1.0
        port_ret = w_fcx * r_fcx + w_scco * r_scco
        idx_close[i] = idx_close[i - 1] * (1.0 + port_ret)

        g_fcx = w_fcx * (1.0 + r_fcx)
        g_scco = w_scco * (1.0 + r_scco)
        total = g_fcx + g_scco
        w_fcx, w_scco = g_fcx / total, g_scco / total

    basket_df = pd.DataFrame(
        {"miner_close": idx_close, "miner_open": idx_open},
        index=dates,
    )

    copx_df = pd.DataFrame(
        {"miner_close": copx["Adj Close"], "miner_open": _adj_open(copx)},
        index=copx.index,
    ).dropna()

    splice_date = copx_df.index.min()
    if splice_date not in basket_df.index:
        splice_date = basket_df.index[basket_df.index.get_indexer([splice_date], method="nearest")[0]]

    scale_factor = copx_df.loc[copx_df.index.min(), "miner_close"] / basket_df.loc[splice_date, "miner_close"]
    pre_copx = basket_df.loc[basket_df.index < copx_df.index.min()].copy()
    pre_copx["miner_close"] *= scale_factor
    pre_copx["miner_open"] *= scale_factor
    pre_copx["proxy_source"] = "FCX_SCCO_50_50"

    live_copx = copx_df.copy()
    live_copx["proxy_source"] = "COPX"

    spliced = _normalize_dt_index(pd.concat([pre_copx, live_copx]).sort_index())
    spliced.index.name = "date"
    return spliced


def _apply_month_end_lag(series: pd.Series, days_after_month_end: int) -> pd.DataFrame:
    """
    Verschiebt eine monatliche FRED-Reihe (auf Monatsersten datiert)
    strikt Point-in-Time auf: Monatsende + Publication Lag.
    """
    df = series.dropna().reset_index()
    df.columns = ["obs_date", "value"]
    df["obs_date"] = _to_dt_ns(df["obs_date"])
    month_end = df["obs_date"] + pd.offsets.MonthEnd(0)
    df["available_date"] = _to_dt_ns(month_end + pd.to_timedelta(days_after_month_end, unit="D"))
    return df[["available_date", "obs_date", "value"]].sort_values("available_date")


def build_spliced_copper_price(
    hg_df: pd.DataFrame,
    pcoppusdm: pd.Series,
    target_dates: pd.DatetimeIndex,
) -> pd.Series:
    """
    Kombiniert FRED PCOPPUSDM (USD/t -> USD/lb, inkl. +45d Lag) als Warm-up vor 08/2000
    mit täglichen COMEX Copper Futures (HG=F) ab Verfügbarkeit.
    """
    target_idx = pd.to_datetime(target_dates).astype("datetime64[ns]")
    hg_close = _normalize_dt_index(hg_df["Close"].dropna().sort_index())
    hg_start = hg_close.index.min()

    lagged_fred = _apply_month_end_lag(
        pcoppusdm / METRIC_TON_TO_LBS,
        PUBLICATION_LAGS["PCOPPUSDM_DAYS_AFTER_MONTH_END"],
    )

    grid = pd.DataFrame({"date": target_idx}).sort_values("date")
    merged_fred = pd.merge_asof(
        grid,
        lagged_fred[["available_date", "value"]],
        left_on="date",
        right_on="available_date",
        direction="backward",
    ).set_index("date")["value"]

    hg_aligned = hg_close.reindex(target_idx).ffill()

    copper = pd.Series(
        np.where(target_idx < hg_start, merged_fred, hg_aligned),
        index=target_idx,
        name="copper_price",
    )
    return copper


def _rolling_percentile(series: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    """
    Berechnet das strikte Point-in-Time-Perzentil des aktuellen Werts
    innerhalb des rückwärtsgerichteten Rolling-Fensters (0.0 bis 1.0).
    """
    mp = min_periods if min_periods is not None else int(window * 0.8)

    def _pct_rank(arr: np.ndarray) -> float:
        valid = arr[~np.isnan(arr)]
        if len(valid) < mp or np.isnan(arr[-1]):
            return np.nan
        return float(np.mean(valid <= arr[-1]))

    return series.rolling(window=window, min_periods=mp).apply(_pct_rank, raw=True)


def run_data_pipeline(force_refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Führt die komplette Point-in-Time-Datenpipeline aus und speichert
    daily_prices.parquet und master_weekly.parquet.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    yf_raw = fetch_all_yf(force_refresh=force_refresh)
    fred_raw = fetch_all_fred(force_refresh=force_refresh)
    cftc_df = fetch_cftc_copper(force_refresh_current_year=force_refresh).copy()

    # Einheitliche datetime64[ns]-Normierung für alle Quellen
    yf_data = {k: _normalize_dt_index(v) for k, v in yf_raw.items()}
    fred_data = {k: _normalize_dt_index(v) for k, v in fred_raw.items()}
    cftc_df["report_date"] = _to_dt_ns(cftc_df["report_date"])

    # 1. Tägliches Basis-Grid (Handelstage des Miner-Proxys)
    daily = build_spliced_miner_proxy(yf_data["COPX"], yf_data["FCX"], yf_data["SCCO"])
    daily["copper_price"] = build_spliced_copper_price(yf_data["HG"], fred_data["PCOPPUSDM"], daily.index)
    daily["gold_price"] = yf_data["GC"]["Close"].reindex(daily.index).ffill()
    daily["spy_close"] = yf_data["SPY"]["Adj Close"].reindex(daily.index).ffill()

    daily.to_parquet(DAILY_PARQUET)
    logger.info("Gespeichert: %s (%d Handelstage)", DAILY_PARQUET.name, len(daily))

    # 2. Wöchentliches Resampling (W-FRI: Freitag-Schlusskurse)
    weekly = _normalize_dt_index(
        daily.resample("W-FRI").last().dropna(subset=["miner_close", "copper_price"])
    )
    weekly.index.name = "week_end"

    last_trade_date = daily.index.to_series().resample("W-FRI").last()
    weekly["last_trade_date"] = _to_dt_ns(last_trade_date.reindex(weekly.index))

    # Markierung abgeschlossener Wochen (verhindert verfrühte Mittwochs-Signale)
    now_ny = pd.Timestamp.now(tz="America/New_York")
    today_ny = now_ny.date()
    weekly["is_complete_week"] = [
        (d.date() < today_ny) or (d.date() == today_ny and now_ny.hour >= 17)
        for d in weekly.index
    ]

    # 3. Point-in-Time Merge: CPIAUCNS (Monatsende + 20 Kalendertage)
    cpi_pit = _apply_month_end_lag(
        fred_data["CPIAUCNS"],
        PUBLICATION_LAGS["CPIAUCNS_DAYS_AFTER_MONTH_END"],
    )
    weekly_reset = weekly.reset_index()
    weekly_reset["week_end"] = _to_dt_ns(weekly_reset["week_end"])

    weekly_reset = pd.merge_asof(
        weekly_reset,
        cpi_pit.rename(columns={"value": "cpi_nsa", "obs_date": "cpi_obs_date", "available_date": "cpi_avail_date"}),
        left_on="week_end",
        right_on="cpi_avail_date",
        direction="backward",
    )

    # 4. Point-in-Time Merge: US High Yield OAS (T+1 Werktag Release)
    hy_pit = fred_data["HY_OAS"].dropna().reset_index()
    hy_pit.columns = ["hy_obs_date", "hy_oas"]
    hy_pit["hy_obs_date"] = _to_dt_ns(hy_pit["hy_obs_date"])
    hy_pit["hy_avail_date"] = _to_dt_ns(
        hy_pit["hy_obs_date"] + pd.offsets.BDay(PUBLICATION_LAGS["HY_OAS_TRADING_DAYS"])
    )
    hy_pit = hy_pit.sort_values("hy_avail_date")

    weekly_reset = pd.merge_asof(
        weekly_reset,
        hy_pit[["hy_avail_date", "hy_obs_date", "hy_oas"]],
        left_on="week_end",
        right_on="hy_avail_date",
        direction="backward",
    )

    # 5. Point-in-Time Merge: CFTC COT (Report Dienstag + 3 Tage = Freitag 15:30 ET)
    cftc_pit = cftc_df.copy()
    cftc_pit["cot_avail_date"] = _to_dt_ns(
        cftc_pit["report_date"] + pd.to_timedelta(PUBLICATION_LAGS["CFTC_COT_CALENDAR_DAYS"], unit="D")
    )
    cftc_pit = cftc_pit.sort_values("cot_avail_date")

    weekly_reset = pd.merge_asof(
        weekly_reset,
        cftc_pit[["cot_avail_date", "report_date", "cot_net_spec_oi", "open_interest"]].rename(
            columns={"report_date": "cot_report_date", "open_interest": "cot_open_interest"}
        ),
        left_on="week_end",
        right_on="cot_avail_date",
        direction="backward",
    )

    # 6. Execution-Preise (erster Handelstag STRIKT NACH week_end -> Montag Open/Close)
    exec_lookup = daily[["miner_open", "miner_close"]].reset_index().rename(
        columns={"date": "exec_date", "miner_open": "exec_open", "miner_close": "exec_close"}
    )
    exec_lookup["exec_date"] = _to_dt_ns(exec_lookup["exec_date"])

    weekly_reset = pd.merge_asof(
        weekly_reset,
        exec_lookup,
        left_on="week_end",
        right_on="exec_date",
        direction="forward",
        allow_exact_matches=False,
    )

    weekly = weekly_reset.set_index("week_end")

    # 7. Ökonomische Basis-Faktoren berechnen
    weekly["real_copper"] = weekly["copper_price"] / (weekly["cpi_nsa"] / 100.0)
    weekly["miners_to_copper"] = weekly["miner_close"] / weekly["copper_price"]
    weekly["copper_to_gold"] = weekly["copper_price"] / weekly["gold_price"]
    weekly["miners_to_spy"] = weekly["miner_close"] / weekly["spy_close"]
    weekly["miner_dd_3y"] = weekly["miner_close"] / weekly["miner_close"].rolling(156, min_periods=52).max() - 1.0

    # 8. Point-in-Time Rolling-Perzentile (3J, 5J, 7J für Sensitivitäts-Checks)
    pct_factors = {
        "real_copper": "real_copper",
        "miners_to_copper": "miners_to_copper",
        "cot_net_spec_oi": "cot",
        "copper_to_gold": "copper_to_gold",
        "hy_oas": "hy_oas",
    }
    for col, short_name in pct_factors.items():
        for label, win in PERCENTILE_WINDOWS_WEEKS.items():
            weekly[f"{short_name}_pct_{label}"] = _rolling_percentile(weekly[col], window=win)

    # 9. Stufe-2 Trend- & Bestätigungs-Indikatoren (Plateau-Fenster 15W–40W)
    for w in SMA_WINDOWS_WEEKS:
        weekly[f"miner_sma_{w}w"] = weekly["miner_close"].rolling(w).mean()
        weekly[f"copper_sma_{w}w"] = weekly["copper_price"].rolling(w).mean()
        weekly[f"rs_spy_sma_{w}w"] = weekly["miners_to_spy"].rolling(w).mean()

    weekly["copper_ret_13w"] = weekly["copper_price"].pct_change(13)
    weekly["miner_low_26w"] = weekly["miner_close"].rolling(26).min().shift(1)

    weekly.to_parquet(WEEKLY_PARQUET)
    logger.info(
        "Gespeichert: %s (%d Wochen, %s bis %s | abgeschlossen: %d)",
        WEEKLY_PARQUET.name,
        len(weekly),
        weekly.index.min().date(),
        weekly.index.max().date(),
        int(weekly["is_complete_week"].sum()),
    )
    return daily, weekly
