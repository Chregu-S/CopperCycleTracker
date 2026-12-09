import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analytics import (
    FACTOR_CATALOG,
    HORIZONS_WEEKS,
    add_composite_and_forward_returns,
    compute_all_factors_summary,
    compute_factor_regression,
    compute_quantile_table,
)
from src.config import BACKTEST_START_DATE, WEEKLY_PARQUET
from src.pipeline import run_data_pipeline
from src.strategy import (
    StrategyConfig,
    compute_backtest_summary,
    run_backtest,
    run_sensitivity_grid,
)

st.set_page_config(
    page_title="Copper Miners Cycle System",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=3600)
def load_weekly_data() -> pd.DataFrame:
    if not WEEKLY_PARQUET.exists():
        _, weekly = run_data_pipeline(force_refresh=False)
        return weekly
    return pd.read_parquet(WEEKLY_PARQUET)


def _fmt_pct(val: float) -> str:
    return "–" if pd.isna(val) else f"{val * 100:.1f}%"


def _format_summary_df(df: pd.DataFrame) -> pd.DataFrame:
    pct_rows = {
        "Total Return",
        "CAGR",
        "Ann. Return (nur investiert)",
        "Ann. Volatilität",
        "Max Drawdown",
        "Exposure (% Zeit)",
        "Hit Rate (Trades)",
        "Ø Trade Return (Netto)",
    }
    formatted = pd.DataFrame(index=df.index, columns=df.columns)
    for row in df.index:
        for col in df.columns:
            val = df.loc[row, col]
            if pd.isna(val):
                formatted.loc[row, col] = "–"
            elif row in pct_rows:
                formatted.loc[row, col] = f"{val * 100:.1f}%"
            elif row == "Abgeschlossene Trades":
                formatted.loc[row, col] = f"{int(val)}"
            else:
                formatted.loc[row, col] = f"{val:.2f}"
    return formatted


# ---------------------------------------------------------------------------
# Sidebar: Daten-Steuerung & Strategie-Parameter
# ---------------------------------------------------------------------------
st.sidebar.title("Copper Cycle Engine V2")

if st.sidebar.button("Daten neu laden (--force)", use_container_width=True):
    with st.spinner("Lade Marktdaten, FRED & CFTC COT..."):
        run_data_pipeline(force_refresh=True)
        st.cache_data.clear()
    st.sidebar.success("Daten aktualisiert.")

weekly_raw = load_weekly_data()
weekly_enriched = add_composite_and_forward_returns(weekly_raw, only_complete_weeks=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Stufe 1: Regime / Setup")
pillar_set = st.sidebar.radio(
    "Faktor-Modell (Säule 2)",
    options=["v2_copper_gold", "v1_miners_copper"],
    format_func=lambda x: "V2: Copper/Gold (empfohlen)" if x == "v2_copper_gold" else "V1: Miners/Copper (Alt)",
)
regime_mode = st.sidebar.radio(
    "Aggregationslogik",
    options=["average", "two_of_three"],
    format_func=lambda x: "Ø Regime-Score" if x == "average" else "Mind. 2 aus 3 Säulen",
)
regime_threshold = st.sidebar.slider("Setup-Schwelle (Perzentil)", 0.15, 0.50, 0.35, 0.05)
pct_window_core = st.sidebar.selectbox("Rolling-Fenster (Real Cu & Säule 2)", ["3y", "5y", "7y"], index=1)
pct_window_cot = st.sidebar.selectbox("Rolling-Fenster (CFTC COT)", ["3y", "5y", "7y"], index=0)
grace_weeks = st.sidebar.slider("Grace-Window nach Setup (Wochen)", 0, 16, 8, 2)

st.sidebar.markdown("---")
st.sidebar.subheader("Stufe 2: Einstiegs-Trigger")
entry_sma = st.sidebar.select_slider("Trend-SMA (Wochen)", options=[15, 20, 25, 30, 40], value=20)
req_sma_rising = st.sidebar.checkbox("V2: Entry-SMA steigend (4W-Slope > 0)", value=True)
req_copper = st.sidebar.checkbox("Bestätigung: Kupfer > SMA", value=True)
req_rs = st.sidebar.checkbox("Zusatz: Relative Stärke (Miners/SPY > SMA)", value=False)

st.sidebar.markdown("---")
st.sidebar.subheader("Stufe 3: Dual-Leash Exit & Kosten")
trend_exit_sma = st.sidebar.select_slider("Weite Leine (Haupttrend-SMA)", options=[25, 30, 40], value=40)
oh_exit_sma = st.sidebar.select_slider("Enge Leine bei Überhitzung (SMA)", options=[15, 20, 25, 30], value=20)
oh_copper = st.sidebar.slider("Überhitzung Real Copper (≥)", 0.70, 0.95, 0.80, 0.05)
oh_cot = st.sidebar.slider("Überhitzung COT (≥)", 0.70, 0.95, 0.85, 0.05)
min_hold_weeks = st.sidebar.slider("Mindest-Haltedauer vor Überhitzungs-Exit (W)", 0, 26, 13, 1)
use_stop = st.sidebar.checkbox("Zusatz: Harter Stop (neues 26W-Tief)", value=False)
cost_bps = st.sidebar.number_input("Kosten + Slippage (bps / Seite)", min_value=0.0, max_value=100.0, value=15.0, step=5.0)
cash_rate_pct = st.sidebar.slider("Cash-Zins wenn nicht investiert (% p.a.)", 0.0, 5.0, 0.0, 0.5)

cfg = StrategyConfig(
    pillar_set=pillar_set,
    pct_window_core=pct_window_core,
    pct_window_cot=pct_window_cot,
    regime_mode=regime_mode,
    regime_threshold=regime_threshold,
    grace_weeks=grace_weeks,
    entry_sma_weeks=entry_sma,
    require_sma_rising=req_sma_rising,
    require_copper_confirm=req_copper,
    require_rs_confirm=req_rs,
    overheat_copper_pct=oh_copper,
    overheat_cot_pct=oh_cot,
    overheat_exit_sma_weeks=oh_exit_sma,
    trend_exit_sma_weeks=trend_exit_sma,
    min_hold_weeks=min_hold_weeks,
    use_stop_loss=use_stop,
    cost_bps_per_side=cost_bps,
    cash_rate_annual=cash_rate_pct / 100.0,
)

bt_full, trades_full = run_backtest(weekly_raw, cfg, start_date=BACKTEST_START_DATE, only_complete_weeks=True)

# ---------------------------------------------------------------------------
# Header & Tabs
# ---------------------------------------------------------------------------
st.title("Copper Miners Cyclical Investing System")
skipped_partial = (
    int((~weekly_raw["is_complete_week"]).sum())
    if "is_complete_week" in weekly_raw.columns
    else 0
)
partial_note = (
    f" | {skipped_partial} laufende unvollständige Woche ausgeblendet"
    if skipped_partial > 0
    else ""
)
st.caption(
    f"Point-in-Time Datensatz (abgeschlossene Wochen): {bt_full.index.min().date()} bis {bt_full.index.max().date()} "
    f"({len(bt_full)} Wochen | Proxy: 50/50 FCX+SCCO vor 04/2010, COPX ab 04/2010{partial_note})"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Live-Zyklus-Monitor",
        "2. Faktor-Validierung (Statistik)",
        "3. 2-Stufen-Backtest & Regime-Split",
        "4. Sensitivität & Overfitting-Check",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Live-Monitor
# ---------------------------------------------------------------------------
with tab1:
    latest = bt_full.iloc[-1]
    status = latest["status"]
    badge_color = {
        "BUY_SIGNAL": "green",
        "INVESTED": "blue",
        "WATCHLIST": "orange",
        "EXIT_SIGNAL": "red",
        "NEUTRAL": "gray",
    }.get(status, "gray")

    p2_label = f"Copper/Gold ({pct_window_core})" if pillar_set == "v2_copper_gold" else f"Miners/Copper ({pct_window_core})"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(f"**Status ({bt_full.index[-1].date()})**")
    c1.markdown(f"### :{badge_color}[{status}]")
    c2.metric("Regime-Score (Ø 3 Säulen)", _fmt_pct(latest["regime_score"]), f"Schwelle ≤ {int(regime_threshold*100)}%")
    c3.metric(f"Real Copper ({pct_window_core})", _fmt_pct(latest[f"real_copper_pct_{pct_window_core}"]), f"${latest['copper_price']:.2f}/lb")
    c4.metric(p2_label, _fmt_pct(latest["pillar2_pct"]))
    c5.metric(f"CFTC COT ({pct_window_cot})", _fmt_pct(latest[f"cot_pct_{pct_window_cot}"]))

    # Daten-Frische & Point-in-Time-Audit
    cot_dt = pd.to_datetime(latest.get("cot_report_date")).strftime("%Y-%m-%d") if pd.notna(latest.get("cot_report_date")) else "–"
    cpi_dt = pd.to_datetime(latest.get("cpi_obs_date")).strftime("%Y-%m") if pd.notna(latest.get("cpi_obs_date")) else "–"
    hy_dt = pd.to_datetime(latest.get("hy_obs_date")).strftime("%Y-%m-%d") if pd.notna(latest.get("hy_obs_date")) else "–"
    st.caption(
        f"**Daten-Frische (Point-in-Time für {bt_full.index[-1].date()}):** "
        f"Letzter Handelstag: `{pd.to_datetime(latest['last_trade_date']).strftime('%Y-%m-%d')}` | "
        f"CFTC COT Stichtag: `{cot_dt}` | FRED CPI Monat: `{cpi_dt}` | HY OAS Stand: `{hy_dt}`"
    )

    fig_live = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.6, 0.4],
        subplot_titles=("Miner-Proxy (Log-Skala) & Einstiegs-/Ausstiegssignale", "Stufe-1 Regime-Score & Einzelsäulen"),
    )

    fig_live.add_trace(
        go.Scatter(x=bt_full.index, y=bt_full["miner_close"], name="Miner Proxy", line=dict(color="#1f77b4", width=2)),
        row=1, col=1,
    )
    fig_live.add_trace(
        go.Scatter(
            x=bt_full.index,
            y=bt_full[f"miner_sma_{entry_sma}w"],
            name=f"Entry {entry_sma}W SMA",
            line=dict(color="gray", width=1, dash="dot"),
        ),
        row=1, col=1,
    )
    fig_live.add_trace(
        go.Scatter(
            x=bt_full.index,
            y=bt_full[f"miner_sma_{trend_exit_sma}w"],
            name=f"Trend {trend_exit_sma}W SMA",
            line=dict(color="#ff7f0e", width=1.2, dash="dash"),
        ),
        row=1, col=1,
    )

    buys = bt_full[bt_full["status"] == "BUY_SIGNAL"]
    exits = bt_full[bt_full["status"] == "EXIT_SIGNAL"]
    fig_live.add_trace(
        go.Scatter(
            x=buys.index, y=buys["miner_close"], mode="markers", name="BUY SIGNAL",
            marker=dict(symbol="triangle-up", size=12, color="green"),
        ),
        row=1, col=1,
    )
    fig_live.add_trace(
        go.Scatter(
            x=exits.index, y=exits["miner_close"], mode="markers", name="EXIT SIGNAL",
            marker=dict(symbol="triangle-down", size=12, color="red"),
        ),
        row=1, col=1,
    )
    fig_live.update_yaxes(type="log", row=1, col=1)

    fig_live.add_trace(
        go.Scatter(x=bt_full.index, y=bt_full["regime_score"] * 100, name="Ø Regime-Score (%)", line=dict(color="#e5e5e5", width=2)),
        row=2, col=1,
    )
    fig_live.add_trace(
        go.Scatter(x=bt_full.index, y=bt_full[f"real_copper_pct_{pct_window_core}"] * 100, name="Real Copper %", line=dict(width=1, dash="dot")),
        row=2, col=1,
    )
    fig_live.add_trace(
        go.Scatter(x=bt_full.index, y=bt_full["pillar2_pct"] * 100, name=f"{p2_label} %", line=dict(width=1, dash="dot")),
        row=2, col=1,
    )
    fig_live.add_trace(
        go.Scatter(x=bt_full.index, y=bt_full[f"cot_pct_{pct_window_cot}"] * 100, name="CFTC COT %", line=dict(width=1, dash="dot")),
        row=2, col=1,
    )
    fig_live.add_hline(y=regime_threshold * 100, line_dash="dash", line_color="green", row=2, col=1)
    fig_live.add_hline(y=oh_copper * 100, line_dash="dash", line_color="red", row=2, col=1)

    fig_live.update_layout(height=680, hovermode="x unified", legend=dict(orientation="h", y=-0.12))
    st.plotly_chart(fig_live, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2: Statistische Faktor-Validierung
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Empirische Faktor-Validierung (Point-in-Time Forward Returns ab 2001)")
    col_sel1, col_sel2, col_sel3 = st.columns([2, 1, 1])
    selected_factor = col_sel1.selectbox(
        "Faktor im Detail prüfen",
        options=list(FACTOR_CATALOG.keys()),
        format_func=lambda k: FACTOR_CATALOG[k]["label"],
    )
    selected_horizon_label = col_sel2.selectbox("Forward-Horizont", list(HORIZONS_WEEKS.keys()), index=1)
    selected_horizon = HORIZONS_WEEKS[selected_horizon_label]
    sample_filter = col_sel3.selectbox("Stichprobe", ["Gesamt (ab 2001)", "Pre-COPX (2001–2010)", "Live COPX (ab 04/2010)"])

    val_df = weekly_enriched.loc[BACKTEST_START_DATE:].copy()
    if sample_filter == "Pre-COPX (2001–2010)":
        val_df = val_df.loc[:"2010-04-19"]
    elif sample_filter == "Live COPX (ab 04/2010)":
        val_df = val_df.loc["2010-04-20":]

    st.markdown("#### Alle Faktoren im Vergleich (Newey-West HAC korrigiert)")
    summary_all = compute_all_factors_summary(val_df, selected_horizon)
    st.dataframe(
        summary_all.style.format(
            {
                "Q1 Ø Ret": "{:.1%}",
                "Q5 Ø Ret": "{:.1%}",
                "Zyklus-Spread": "{:+.1%}",
                "Spearman ρ": "{:+.2f}",
                "HAC t-Stat": "{:+.2f}",
                "HAC p-Wert": "{:.3f}",
                "R²": "{:.1%}",
            },
            na_rep="–",
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown(f"#### Detail-Analyse: {FACTOR_CATALOG[selected_factor]['label']} ({selected_horizon_label})")
    qt = compute_quantile_table(
        val_df,
        selected_factor,
        selected_horizon,
        is_percentile=FACTOR_CATALOG[selected_factor]["is_percentile"],
    )
    reg = compute_factor_regression(val_df, selected_factor, selected_horizon)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Spearman Rangkorrelation", f"{reg['spearman_rho']:+.2f}" if pd.notna(reg["spearman_rho"]) else "–")
    m2.metric("Newey-West t-Statistik", f"{reg['hac_tstat']:+.2f}" if pd.notna(reg["hac_tstat"]) else "–")
    m3.metric("Newey-West p-Wert", f"{reg['hac_pvalue']:.3f}" if pd.notna(reg["hac_pvalue"]) else "–")
    m4.metric("Erklärte Varianz (R²)", f"{reg['r_squared'] * 100:.1f}%" if pd.notna(reg["r_squared"]) else "–")

    if not qt.empty:
        c_left, c_right = st.columns([1.2, 1])
        fig_q = px.bar(
            qt,
            x="bucket",
            y="Mean_Return",
            text=qt["Mean_Return"].apply(lambda x: f"{x * 100:.1f}%"),
            title=f"Ø {selected_horizon_label} Forward Return nach Faktor-Quintil",
            labels={"bucket": "Faktor-Quintil", "Mean_Return": "Ø Forward Return"},
            color="Mean_Return",
            color_continuous_scale="RdYlGn",
        )
        fig_q.update_yaxes(tickformat=".0%")
        fig_q.update_layout(showlegend=False, coloraxis_showscale=False)
        c_left.plotly_chart(fig_q, use_container_width=True)

        c_right.dataframe(
            qt.style.format(
                {
                    "Mean_Return": "{:.1%}",
                    "Median_Return": "{:.1%}",
                    "Hit_Rate": "{:.1%}",
                    "Std_Dev": "{:.1%}",
                    "Min_Return": "{:.1%}",
                    "Max_Return": "{:.1%}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

# ---------------------------------------------------------------------------
# TAB 3: 2-Stufen-Backtest & Regime-Split
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Gesamt-Backtest vs. Buy & Hold (2001 – heute)")
    summary_full = compute_backtest_summary(bt_full, trades_full)

    col_eq, col_tbl = st.columns([1.6, 1])

    fig_eq = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.68, 0.32],
        subplot_titles=("Kapitalkurve (Log-Skala, Start = 1.0)", "Drawdown"),
    )
    fig_eq.add_trace(
        go.Scatter(x=bt_full.index, y=bt_full["strat_equity"], name="2-Stufen-Strategie", line=dict(color="#2ca02c", width=2.2)),
        row=1, col=1,
    )
    fig_eq.add_trace(
        go.Scatter(x=bt_full.index, y=bt_full["bh_equity"], name="Buy & Hold (Proxy)", line=dict(color="#7f7f7f", width=1.6)),
        row=1, col=1,
    )
    fig_eq.update_yaxes(type="log", row=1, col=1)

    fig_eq.add_trace(
        go.Scatter(x=bt_full.index, y=bt_full["strat_dd"] * 100, name="DD Strategie (%)", fill="tozeroy", line=dict(color="#2ca02c")),
        row=2, col=1,
    )
    fig_eq.add_trace(
        go.Scatter(x=bt_full.index, y=bt_full["bh_dd"] * 100, name="DD Buy & Hold (%)", line=dict(color="#7f7f7f", dash="dot")),
        row=2, col=1,
    )
    fig_eq.update_layout(height=540, hovermode="x unified", legend=dict(orientation="h", y=-0.12))
    col_eq.plotly_chart(fig_eq, use_container_width=True)

    col_tbl.dataframe(_format_summary_df(summary_full), use_container_width=True)

    st.markdown("---")
    st.subheader("Survivorship- & Out-of-Sample-Split: Pre-COPX vs. Live COPX")
    bt_pre, tr_pre = run_backtest(weekly_raw, cfg, start_date=BACKTEST_START_DATE, end_date="2010-04-19", only_complete_weeks=True)
    bt_live, tr_live = run_backtest(weekly_raw, cfg, start_date="2010-04-20", only_complete_weeks=True)

    sp1, sp2 = st.columns(2)
    sp1.markdown("**Regime A: Pre-COPX Basket (`FCX`+`SCCO`, 2001–04/2010)**")
    sp1.dataframe(_format_summary_df(compute_backtest_summary(bt_pre, tr_pre)), use_container_width=True)

    sp2.markdown("**Regime B: Live ETF (`COPX`, 04/2010–heute)**")
    sp2.dataframe(_format_summary_df(compute_backtest_summary(bt_live, tr_live)), use_container_width=True)

    st.markdown("---")
    st.subheader("Komplettes Trade-Log (inkl. Ausführungskosten)")
    if not trades_full.empty:
        display_trades = trades_full.copy()
        for dc in ["entry_signal_date", "entry_exec_date", "exit_signal_date", "exit_exec_date"]:
            display_trades[dc] = pd.to_datetime(display_trades[dc]).dt.strftime("%Y-%m-%d").fillna("–")
        st.dataframe(
            display_trades.style.format(
                {
                    "entry_price": "{:.2f}",
                    "exit_price": "{:.2f}",
                    "entry_regime_score": "{:.1%}",
                    "net_return": "{:+.1%}",
                },
                na_rep="–",
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Mit den aktuellen Parametern wurden keine Trades ausgelöst.")

# ---------------------------------------------------------------------------
# TAB 4: Sensitivitäts- & Overfitting-Check
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Parameter-Stabilität (Anti-Overfitting-Heatmap)")
    st.caption(
        "Gesunde Strategien zeigen ein breites grünes Plateau statt eines einzelnen isolierten Optimums. "
        "Alle übrigen Sidebar-Parameter bleiben konstant."
    )

    if st.button("Sensitivitäts-Grid berechnen", type="primary"):
        with st.spinner("Berechne 25 Backtest-Kombinationen..."):
            thresholds = [0.20, 0.25, 0.30, 0.35, 0.40]
            smas = [15, 20, 25, 30, 40]
            sharpe_grid, cagr_grid = run_sensitivity_grid(weekly_raw, cfg, thresholds, smas)

        h1, h2 = st.columns(2)
        fig_sh = px.imshow(
            sharpe_grid,
            text_auto=".2f",
            color_continuous_scale="RdYlGn",
            title="Sharpe Ratio (Stufe-1-Schwelle vs. Stufe-2-SMA)",
            labels=dict(x="Stufe-2 Trend-SMA", y="Stufe-1 Schwelle", color="Sharpe"),
        )
        h1.plotly_chart(fig_sh, use_container_width=True)

        fig_cg = px.imshow(
            cagr_grid * 100,
            text_auto=".1f",
            color_continuous_scale="RdYlGn",
            title="CAGR in % (Stufe-1-Schwelle vs. Stufe-2-SMA)",
            labels=dict(x="Stufe-2 Trend-SMA", y="Stufe-1 Schwelle", color="CAGR %"),
        )
        h2.plotly_chart(fig_cg, use_container_width=True)
