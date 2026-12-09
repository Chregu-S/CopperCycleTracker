from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np
import pandas as pd

from src.config import BACKTEST_START_DATE


@dataclass(frozen=True)
class StrategyConfig:
    # Stufe 1: Setup / Regime
    pillar_set: str = "v2_copper_gold"   # "v2_copper_gold" oder "v1_miners_copper"
    pct_window_core: str = "5y"          # "3y", "5y", "7y" für Real Copper & Säule 2
    pct_window_cot: str = "3y"           # "3y", "5y", "7y" für CFTC COT
    regime_mode: str = "average"         # "average" oder "two_of_three"
    regime_threshold: float = 0.30       # Mitte des Stabilitäts-Plateaus (20%–40%)
    grace_weeks: int = 8                 # Wie lange Setup nach Verlassen noch aktiv bleibt

    # Stufe 2: Trigger / Timing
    entry_sma_weeks: int = 20            # 15, 20, 25, 30, 40
    require_sma_rising: bool = True      # Entry-SMA heute > vor 4 Wochen
    require_copper_confirm: bool = True  # HG=F > Copper SMA
    require_rs_confirm: bool = False     # Optional: Miners/SPY > RS SMA

    # Stufe 3: Dual-Leash Exit & Risiko
    overheat_copper_pct: float = 0.80    # Überhitzung Real Copper
    overheat_cot_pct: float = 0.85       # Überhitzung COT
    overheat_exit_sma_weeks: int = 20    # Enge Leine bei Überhitzung
    trend_exit_sma_weeks: int = 40       # Weite Leine im normalen Aufschwung (2W-Bestätigung)
    min_hold_weeks: int = 13             # Mindest-Haltedauer bevor Überhitzungs-Exit feuert
    use_stop_loss: bool = False          # Optionaler harter 26W-Tief Stop

    # Ausführungskosten & Cash-Zins
    cost_bps_per_side: float = 15.0      # Slippage + Kommission je Einstieg/Ausstieg
    cash_rate_annual: float = 0.0        # Optionaler Geldmarkt-Zins (z. B. 0.03 für 3% p.a.)


def run_backtest(
    weekly: pd.DataFrame,
    cfg: StrategyConfig,
    start_date: str = BACKTEST_START_DATE,
    end_date: str | None = None,
    only_complete_weeks: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Führt die V2.1 2-Stufen-State-Machine (inkl. Grace-Reset & 2W-Trendbruch-Filter)
    strikt Point-in-Time aus. Gibt (backtest_df, trades_df) zurück.
    """
    base = weekly.copy()
    if only_complete_weeks and "is_complete_week" in base.columns:
        base = base[base["is_complete_week"]].copy()

    col_rc = f"real_copper_pct_{cfg.pct_window_core}"
    col_p2 = (
        f"copper_to_gold_pct_{cfg.pct_window_core}"
        if cfg.pillar_set == "v2_copper_gold"
        else f"miners_to_copper_pct_{cfg.pct_window_core}"
    )
    col_cot = f"cot_pct_{cfg.pct_window_cot}"
    col_m_sma = f"miner_sma_{cfg.entry_sma_weeks}w"
    col_c_sma = f"copper_sma_{cfg.entry_sma_weeks}w"
    col_rs_sma = f"rs_spy_sma_{cfg.entry_sma_weeks}w"
    col_oh_sma = f"miner_sma_{cfg.overheat_exit_sma_weeks}w"
    col_long_sma = f"miner_sma_{cfg.trend_exit_sma_weeks}w"

    base["_entry_sma_rising"] = base[col_m_sma] > base[col_m_sma].shift(4)

    df = base.loc[start_date:end_date].copy() if end_date else base.loc[start_date:].copy()

    # Stufe 1 Basis-Signale
    pillar_cols = [col_rc, col_p2, col_cot]
    df["regime_score"] = df[pillar_cols].mean(axis=1)
    df["pillar2_pct"] = df[col_p2]

    if cfg.regime_mode == "average":
        stage1_raw = df["regime_score"] <= cfg.regime_threshold
    else:
        n_avail = df[pillar_cols].notna().sum(axis=1)
        hits = (
            (df[col_rc] <= cfg.regime_threshold).fillna(False).astype(int)
            + (df[col_p2] <= cfg.regime_threshold).fillna(False).astype(int)
            + (df[col_cot] <= cfg.regime_threshold).fillna(False).astype(int)
        )
        stage1_raw = (n_avail >= 2) & (hits >= 2)

    # Stufe 2 Basis-Signale
    stage2_ok = df["miner_close"] > df[col_m_sma]
    if cfg.require_sma_rising:
        stage2_ok = stage2_ok & df["_entry_sma_rising"]
    if cfg.require_copper_confirm:
        stage2_ok = stage2_ok & (df["copper_price"] > df[col_c_sma])
    if cfg.require_rs_confirm:
        stage2_ok = stage2_ok & (df["miners_to_spy"] > df[col_rs_sma])

    # Stufe 3 Überhitzungs-Regime
    overheated = (
        (df[col_rc] >= cfg.overheat_copper_pct)
        | (df[col_cot] >= cfg.overheat_cot_pct)
    )
    stop_exit = (
        (df["miner_close"] < df["miner_low_26w"])
        if cfg.use_stop_loss
        else pd.Series(False, index=df.index)
    )

    # Chronologische State-Machine
    n = len(df)
    statuses: list[str] = []
    stage1_active_arr = np.zeros(n, dtype=bool)
    target_pos = np.zeros(n, dtype=int)
    exit_reasons: list[str] = []

    in_pos = False
    reclaimed_long_trend = False
    below_long_trend_streak = 0
    entry_bar_idx = -1
    weeks_since_s1 = 999
    trades: list[dict] = []
    open_trade: dict | None = None

    idx_dates = df.index
    exec_dates = df["exec_date"].to_numpy()
    exec_opens = df["exec_open"].to_numpy()
    miner_closes = df["miner_close"].to_numpy()
    entry_sma_arr = df[col_m_sma].to_numpy()
    sma_rising_arr = df["_entry_sma_rising"].fillna(False).to_numpy()
    oh_sma_arr = df[col_oh_sma].to_numpy()
    long_sma_arr = df[col_long_sma].to_numpy()

    s1_raw_arr = stage1_raw.fillna(False).to_numpy()
    s2_ok_arr = stage2_ok.fillna(False).to_numpy()
    oh_arr = overheated.fillna(False).to_numpy()
    st_exit_arr = stop_exit.fillna(False).to_numpy()
    score_arr = df["regime_score"].to_numpy()

    cost_rate = cfg.cost_bps_per_side / 10_000.0

    for i in range(n):
        if s1_raw_arr[i]:
            weeks_since_s1 = 0
        else:
            weeks_since_s1 += 1

        s1_active = weeks_since_s1 <= cfg.grace_weeks
        stage1_active_arr[i] = s1_active
        reason = ""

        if not in_pos:
            if s1_active and s2_ok_arr[i]:
                in_pos = True
                entry_bar_idx = i
                reclaimed_long_trend = bool(
                    not np.isnan(long_sma_arr[i]) and miner_closes[i] >= long_sma_arr[i]
                )
                below_long_trend_streak = 0
                status = "BUY_SIGNAL"
                open_trade = {
                    "entry_signal_date": idx_dates[i],
                    "entry_exec_date": exec_dates[i],
                    "entry_price": float(exec_opens[i]) if not np.isnan(exec_opens[i]) else float(miner_closes[i]),
                    "entry_regime_score": float(score_arr[i]) if not np.isnan(score_arr[i]) else np.nan,
                }
            elif s1_active:
                status = "WATCHLIST"
            else:
                status = "NEUTRAL"
        else:
            hold_weeks = i - entry_bar_idx
            if not np.isnan(long_sma_arr[i]):
                if miner_closes[i] >= long_sma_arr[i]:
                    reclaimed_long_trend = True
                    below_long_trend_streak = 0
                elif reclaimed_long_trend:
                    below_long_trend_streak += 1

            # Dual-Leash Exit-Hierarchie (2W-Bestätigung gegen 40W-SMA-Sägezahn)
            trig_overheat = (
                oh_arr[i]
                and (hold_weeks >= cfg.min_hold_weeks)
                and (not np.isnan(oh_sma_arr[i]))
                and (miner_closes[i] < oh_sma_arr[i])
            )
            trig_long_trend = reclaimed_long_trend and (below_long_trend_streak >= 2)
            trig_failed_bottom = (
                (not reclaimed_long_trend)
                and (not np.isnan(entry_sma_arr[i]))
                and (miner_closes[i] < entry_sma_arr[i])
                and (not sma_rising_arr[i])
            )
            trig_stop = bool(st_exit_arr[i])

            if trig_overheat or trig_long_trend or trig_failed_bottom or trig_stop:
                in_pos = False
                reclaimed_long_trend = False
                below_long_trend_streak = 0
                weeks_since_s1 = 999  # Zwingend frisches Stufe-1-Setup für nächsten Trade
                status = "EXIT_SIGNAL"
                if trig_overheat:
                    reason = "OVERHEAT_TRENDBREAK"
                elif trig_long_trend:
                    reason = f"LONG_TREND_{cfg.trend_exit_sma_weeks}W"
                elif trig_failed_bottom:
                    reason = "FAILED_BOTTOM"
                else:
                    reason = "STOP_26W_LOW"

                if open_trade is not None:
                    exit_px = float(exec_opens[i]) if not np.isnan(exec_opens[i]) else float(miner_closes[i])
                    gross_ret = exit_px / open_trade["entry_price"] - 1.0
                    net_ret = (1.0 + gross_ret) * (1.0 - cost_rate) ** 2 - 1.0
                    trades.append(
                        {
                            **open_trade,
                            "exit_signal_date": idx_dates[i],
                            "exit_exec_date": exec_dates[i],
                            "exit_price": exit_px,
                            "exit_reason": reason,
                            "holding_weeks": hold_weeks,
                            "net_return": net_ret,
                            "status": "CLOSED",
                        }
                    )
                    open_trade = None
            else:
                status = "INVESTED"

        statuses.append(status)
        target_pos[i] = 1 if in_pos else 0
        exit_reasons.append(reason)

    # Offenen Trade am Ende mark-to-market dokumentieren
    if open_trade is not None:
        mtm_px = float(miner_closes[-1])
        net_ret = (mtm_px / open_trade["entry_price"]) * (1.0 - cost_rate) - 1.0
        hold_weeks = (n - 1) - entry_bar_idx
        trades.append(
            {
                **open_trade,
                "exit_signal_date": pd.NaT,
                "exit_exec_date": pd.NaT,
                "exit_price": mtm_px,
                "exit_reason": "OPEN_POSITION",
                "holding_weeks": hold_weeks,
                "net_return": net_ret,
                "status": "OPEN",
            }
        )

    df["stage1_raw"] = stage1_raw
    df["stage1_active"] = stage1_active_arr
    df["stage2_ok"] = stage2_ok
    df["status"] = statuses
    df["target_pos"] = target_pos
    df["exit_reason"] = exit_reasons

    exec_series = df["exec_open"].copy()
    if pd.isna(exec_series.iloc[-1]):
        exec_series.iloc[-1] = df["miner_close"].iloc[-1]

    held_pos = df["target_pos"].shift(1).fillna(0).astype(int)
    turnover = df["target_pos"].diff().abs().fillna(df["target_pos"].abs())

    bh_ret = exec_series.pct_change().fillna(0.0)
    weekly_cash_ret = (1.0 + cfg.cash_rate_annual) ** (1.0 / 52.0) - 1.0
    strat_gross = held_pos * bh_ret + (1 - held_pos) * weekly_cash_ret
    tx_cost = turnover.shift(1).fillna(0.0) * cost_rate
    strat_net = strat_gross - tx_cost

    df["held_pos"] = held_pos
    df["bh_ret"] = bh_ret
    df["strat_ret"] = strat_net
    df["bh_equity"] = (1.0 + bh_ret).cumprod()
    df["strat_equity"] = (1.0 + strat_net).cumprod()
    df["bh_dd"] = df["bh_equity"] / df["bh_equity"].cummax() - 1.0
    df["strat_dd"] = df["strat_equity"] / df["strat_equity"].cummax() - 1.0

    trades_df = pd.DataFrame(trades)
    return df, trades_df


def _calc_series_metrics(ret: pd.Series) -> dict[str, float]:
    n_weeks = len(ret)
    if n_weeks < 2:
        return {}
    years = n_weeks / 52.0
    equity = (1.0 + ret).cumprod()
    total_ret = float(equity.iloc[-1] - 1.0)
    cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else np.nan
    ann_vol = float(ret.std() * np.sqrt(52))
    sharpe = float((ret.mean() * 52) / ann_vol) if ann_vol > 0 else np.nan

    downside = ret[ret < 0]
    down_vol = float(downside.std() * np.sqrt(52)) if len(downside) > 1 else np.nan
    sortino = float((ret.mean() * 52) / down_vol) if down_vol and down_vol > 0 else np.nan

    max_dd = float((equity / equity.cummax() - 1.0).min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else np.nan

    return {
        "Total Return": total_ret,
        "CAGR": cagr,
        "Ann. Volatilität": ann_vol,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Max Drawdown": max_dd,
        "Calmar Ratio": calmar,
    }


def compute_backtest_summary(bt_df: pd.DataFrame, trades_df: pd.DataFrame) -> pd.DataFrame:
    """Erstellt eine Vergleichstabelle: 2-Stufen-Strategie vs. Buy & Hold."""
    s_metrics = _calc_series_metrics(bt_df["strat_ret"])
    b_metrics = _calc_series_metrics(bt_df["bh_ret"])

    exposure = float(bt_df["target_pos"].mean())

    inv_rets = bt_df.loc[bt_df["held_pos"] == 1, "strat_ret"]
    if len(inv_rets) >= 4:
        inv_cagr = float((1.0 + inv_rets).prod() ** (52.0 / len(inv_rets)) - 1.0)
    else:
        inv_cagr = np.nan

    closed = trades_df[trades_df["status"] == "CLOSED"] if not trades_df.empty else pd.DataFrame()
    n_trades = len(closed)
    hit_rate = float((closed["net_return"] > 0).mean()) if n_trades > 0 else np.nan
    avg_trade = float(closed["net_return"].mean()) if n_trades > 0 else np.nan

    s_metrics["Ann. Return (nur investiert)"] = inv_cagr
    s_metrics["Exposure (% Zeit)"] = exposure
    s_metrics["Abgeschlossene Trades"] = float(n_trades)
    s_metrics["Hit Rate (Trades)"] = hit_rate
    s_metrics["Ø Trade Return (Netto)"] = avg_trade

    b_metrics["Ann. Return (nur investiert)"] = b_metrics.get("CAGR", np.nan)
    b_metrics["Exposure (% Zeit)"] = 1.0
    b_metrics["Abgeschlossene Trades"] = 1.0
    b_metrics["Hit Rate (Trades)"] = 1.0 if b_metrics.get("Total Return", 0) > 0 else 0.0
    b_metrics["Ø Trade Return (Netto)"] = b_metrics.get("Total Return", np.nan)

    return pd.DataFrame({"2-Stufen-Strategie": s_metrics, "Buy & Hold (Proxy)": b_metrics})


def run_sensitivity_grid(
    weekly: pd.DataFrame,
    base_cfg: StrategyConfig,
    thresholds: list[float],
    sma_windows: list[int],
    start_date: str = BACKTEST_START_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prüft Parameter-Stabilität (Anti-Overfitting-Check) über ein 2D-Grid aus
    Stufe-1-Schwellenwert und Stufe-2-SMA-Fenster.
    """
    sharpe_grid = pd.DataFrame(index=thresholds, columns=sma_windows, dtype=float)
    cagr_grid = pd.DataFrame(index=thresholds, columns=sma_windows, dtype=float)

    for thr in thresholds:
        for sma in sma_windows:
            cfg = replace(base_cfg, regime_threshold=thr, entry_sma_weeks=sma)
            bt, _ = run_backtest(weekly, cfg, start_date=start_date)
            m = _calc_series_metrics(bt["strat_ret"])
            sharpe_grid.loc[thr, sma] = m.get("Sharpe Ratio", np.nan)
            cagr_grid.loc[thr, sma] = m.get("CAGR", np.nan)

    sharpe_grid.index = [f"≤ {int(t * 100)}%" for t in thresholds]
    sharpe_grid.columns = [f"{w}W SMA" for w in sma_windows]
    cagr_grid.index = sharpe_grid.index
    cagr_grid.columns = sharpe_grid.columns
    return sharpe_grid, cagr_grid
