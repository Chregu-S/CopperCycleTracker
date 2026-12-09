from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import statsmodels.api as sm

HORIZONS_WEEKS = {
    "6M (26W)": 26,
    "12M (52W)": 52,
    "24M (104W)": 104,
}

# Übersicht aller validierbaren Faktoren (V2 Kern + V1 Vergleich + Diagnose)
FACTOR_CATALOG = {
    "regime_score_v2": {
        "label": "V2 Regime-Score (Ø Real Cu 5J + Copper/Gold 5J + COT 3J)",
        "is_percentile": True,
        "invert": False,
    },
    "regime_score_v1": {
        "label": "V1 Regime-Score (Alt: Real Cu + Miners/Cu + COT)",
        "is_percentile": True,
        "invert": False,
    },
    "real_copper_pct_5y": {
        "label": "Säule 1: Realer Kupferpreis (5J-Perzentil)",
        "is_percentile": True,
        "invert": False,
    },
    "copper_to_gold_pct_5y": {
        "label": "Säule 2 (V2): Copper/Gold-Ratio (5J-Perzentil)",
        "is_percentile": True,
        "invert": False,
    },
    "cot_pct_3y": {
        "label": "Säule 3: CFTC COT Spekulanten-Positionierung (3J-Perzentil)",
        "is_percentile": True,
        "invert": False,
    },
    "hy_oas_pct_5y": {
        "label": "Diagnose: US High Yield OAS Stress (5J-Perzentil, hoch = Stress)",
        "is_percentile": True,
        "invert": True,
    },
    "miners_to_copper_pct_5y": {
        "label": "Archiv (V1): Miners/Copper-Ratio (5J-Perzentil)",
        "is_percentile": True,
        "invert": False,
    },
    "miner_dd_3y": {
        "label": "Diagnose: Miner-Proxy 3J-Drawdown",
        "is_percentile": False,
        "invert": False,
    },
}


def add_composite_and_forward_returns(
    weekly: pd.DataFrame,
    only_complete_weeks: bool = True,
) -> pd.DataFrame:
    """
    Ergänzt V2- und V1-Regime-Scores sowie Forward Returns auf Basis von
    exec_open (strikt t+1 Montag Open -> kein Same-Bar-Bias).
    """
    df = weekly.copy()
    if only_complete_weeks and "is_complete_week" in df.columns:
        df = df[df["is_complete_week"]].copy()

    # V2 Kern-Score: Real Copper + Copper/Gold + CFTC COT (skipna=True für Warm-up 2001–2004)
    df["regime_score_v2"] = df[
        ["real_copper_pct_5y", "copper_to_gold_pct_5y", "cot_pct_3y"]
    ].mean(axis=1)

    # V1 Vergleichs-Score
    df["regime_score_v1"] = df[
        ["real_copper_pct_5y", "miners_to_copper_pct_5y", "cot_pct_3y"]
    ].mean(axis=1)

    # Forward Returns: Einstieg Montag nach Woche t -> Ausstieg Montag nach Woche t + h
    for _, h in HORIZONS_WEEKS.items():
        df[f"fwd_ret_{h}w"] = df["exec_open"].shift(-h) / df["exec_open"] - 1.0

    return df


def compute_quantile_table(
    df: pd.DataFrame,
    factor_col: str,
    horizon_weeks: int,
    is_percentile: bool = True,
) -> pd.DataFrame:
    """Berechnet Forward-Return-Statistiken nach Faktor-Quintilen."""
    ret_col = f"fwd_ret_{horizon_weeks}w"
    sub = df[[factor_col, ret_col]].dropna().copy()

    if len(sub) < 25:
        return pd.DataFrame()

    if is_percentile:
        bins = [-0.001, 0.20, 0.40, 0.60, 0.80, 1.001]
        labels = ["Q1 (0–20%)", "Q2 (20–40%)", "Q3 (40–60%)", "Q4 (60–80%)", "Q5 (80–100%)"]
        sub["bucket"] = pd.cut(sub[factor_col], bins=bins, labels=labels, include_lowest=True)
    else:
        sub["bucket"] = pd.qcut(
            sub[factor_col],
            q=5,
            labels=["Q1 (Tief)", "Q2", "Q3", "Q4", "Q5 (Hoch)"],
            duplicates="drop",
        )

    grouped = sub.groupby("bucket", observed=False)[ret_col].agg(
        Wochen="count",
        Mean_Return="mean",
        Median_Return="median",
        Hit_Rate=lambda s: float((s > 0).mean()) if len(s) > 0 else np.nan,
        Std_Dev="std",
        Min_Return="min",
        Max_Return="max",
    )
    return grouped.reset_index()


def compute_factor_regression(
    df: pd.DataFrame,
    factor_col: str,
    horizon_weeks: int,
) -> dict[str, float]:
    """
    Führt eine OLS-Regression mit Newey-West (HAC) Standardfehlern sowie
    eine Spearman-Rangkorrelation für überlappende Forward Returns durch.
    """
    ret_col = f"fwd_ret_{horizon_weeks}w"
    sub = df[[factor_col, ret_col]].dropna()

    if len(sub) < max(30, horizon_weeks + 5):
        return {
            "n_obs": float(len(sub)),
            "spearman_rho": np.nan,
            "ols_beta": np.nan,
            "hac_tstat": np.nan,
            "hac_pvalue": np.nan,
            "r_squared": np.nan,
        }

    x = sub[factor_col].astype(float)
    y = sub[ret_col].astype(float)

    rho, _ = spearmanr(x, y)
    X = sm.add_constant(x)
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": horizon_weeks})

    return {
        "n_obs": float(len(sub)),
        "spearman_rho": float(rho),
        "ols_beta": float(model.params.iloc[1]),
        "hac_tstat": float(model.tvalues.iloc[1]),
        "hac_pvalue": float(model.pvalues.iloc[1]),
        "r_squared": float(model.rsquared),
    }


def compute_all_factors_summary(df: pd.DataFrame, horizon_weeks: int) -> pd.DataFrame:
    """Vergleicht alle Katalog-Faktoren kompakt für einen Horizont."""
    rows = []
    for col, meta in FACTOR_CATALOG.items():
        if col not in df.columns:
            continue
        reg = compute_factor_regression(df, col, horizon_weeks)
        qt = compute_quantile_table(df, col, horizon_weeks, is_percentile=meta["is_percentile"])

        q1_mean = qt.iloc[0]["Mean_Return"] if len(qt) >= 5 else np.nan
        q5_mean = qt.iloc[-1]["Mean_Return"] if len(qt) >= 5 else np.nan
        spread = (q5_mean - q1_mean) if meta["invert"] else (q1_mean - q5_mean)

        rows.append(
            {
                "Faktor": meta["label"],
                "N": int(reg["n_obs"]),
                "Q1 Ø Ret": q1_mean,
                "Q5 Ø Ret": q5_mean,
                "Zyklus-Spread": spread,
                "Spearman ρ": reg["spearman_rho"],
                "HAC t-Stat": reg["hac_tstat"],
                "HAC p-Wert": reg["hac_pvalue"],
                "R²": reg["r_squared"],
            }
        )
    return pd.DataFrame(rows)
