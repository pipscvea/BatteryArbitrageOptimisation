"""Performance dashboard builder — one self-contained HTML file from real pipeline runs.

    python dashboard.py                 # historical panels from the market CSVs
    python dashboard.py --live          # + live view from the latest BMRS periods
    python dashboard.py --live --every 30   # regenerate every 30 min (scheduled mode)

Nothing in the output is hand-entered: every figure is computed here, at build time, by
the same code as ``robustness.py`` (walk-forward), ``risk.py`` (risk) and
``calibration.py`` (probability calibration). The page embeds its data as JSON and draws
its own SVG charts, so it has no network dependencies and can be opened from disk,
emailed or hosted as a static file.

Outputs (all gitignored — regenerate, never commit):
    outputs/dashboard.html        the dashboard
    outputs/dashboard_data.json   the exact data behind it
    outputs/history_cache.json    cached historical block (the walk-forward is slow)
    LiveData/*.csv                cache of recently fetched BMRS data (--live)

Panels: historical market data · historical performance · profit capture vs the LP
optimum · forecasting metrics (incl. near-term expected £ with an uncertainty band) ·
risk · and, with ``--live``, per-hour strategy-vs-market performance.

LIVE MODE CAVEAT (also printed on the page): features use BMRS *outturn* data. Prices
and demand for a settlement period are published only after it ends, so "now" is the
last period with complete data, and a real trader would not have had every input at the
decision instant. The live view is a faithful near-real-time *replay*, not an execution
record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import benchmarks
from calibration import SIDES, calibration_report, purge, reliability_curve, side_labels
from config import BatteryConfig, TradingConfig, load_battery_config, load_trading_config
from decision import decide
from evaluate import evaluate
from features import active_feature_columns, build_features
from forecasting import fit_regressor
from labels import forward_price_change
from optimize import optimal_dispatch
from simulate import simulate

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
LIVE_DIR = ROOT / "LiveData"
TEMPLATE = ROOT / "dashboard_template.html"
CACHE_VERSION = 1                      # bump to invalidate outputs/history_cache.json

EXPECT_HOURS = (1, 2, 4, 6, 12, 24)    # near-term expectation horizons
REGIME_SHORT = {"high volatility": "High vol", "low volatility": "Low vol",
                "price spike (>1.5x 48-mean)": "Price spike", "negative price": "Negative price",
                "all periods": "All"}


# ------------------------------------------------------------------ small helpers
def to_ms(index) -> list:
    """Datetime index -> epoch milliseconds (naive timestamps are taken as UTC)."""
    idx = pd.DatetimeIndex(index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return [int(v) for v in (idx.tz_localize(None) - pd.Timestamp(0)) // pd.Timedelta("1ms")]


def clean(obj):
    """Make ``obj`` strict-JSON safe: numpy scalars -> python, NaN/inf -> None."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray, pd.Series, pd.Index)):
        return [clean(v) for v in list(obj)]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if obj is pd.NaT:
        return None
    return obj


def _round(series, nd: int = 1) -> list:
    return [None if pd.isna(v) else round(float(v), nd) for v in series]


def _action(kwh: float) -> str:
    return "charge" if kwh > 1e-9 else "discharge" if kwh < -1e-9 else "hold"


def _periods_per_hour(batt: BatteryConfig) -> int:
    return int(round(1.0 / batt.settlement_period_hours))


# ------------------------------------------------------------------ historical blocks
def market_block(df: pd.DataFrame) -> dict:
    """Hourly means of the market series (price, demand, drivers) for the range panel."""
    hourly = df.resample("1h").mean()
    block = {
        "t0": to_ms(hourly.index[:1])[0], "step_ms": 3_600_000,
        "ssp": _round(hourly["SystemSellPrice"], 2), "sbp": _round(hourly["SystemBuyPrice"], 2),
        "demand": _round(hourly["Demand"], 0),
        "single_price_share": float((df["SystemSellPrice"] == df["SystemBuyPrice"]).mean()),
    }
    for key, col in (("wind", "Wind"), ("ic", "InterconnectorNet"), ("gas", "Gas")):
        block[key] = _round(hourly[col], 0) if col in hourly.columns else None
    return block


def performance_block(wf) -> dict:
    """Per-quarter table + daily cumulative P&L per strategy, from the walk-forward."""
    quarters = [q.__dict__.copy() for q in wf.results]
    daily = wf.pnl.cumsum().resample("1D").last().ffill()
    equity = {"t": to_ms(daily.index)}
    for col in wf.pnl.columns:
        equity[col] = _round(daily[col], 0)
    tot = {c: float(wf.pnl[c].sum()) for c in wf.pnl.columns}
    # Totals from the per-quarter results (the reported numbers), not the stitched curve.
    for key in ("ml", "conf", "lp", "myopic", "naive"):
        tot[key] = float(sum(getattr(q, f"{key}_pnl") for q in wf.results))
    n = len(wf.results)
    tot.update(
        capture=tot["ml"] / tot["lp"] if tot["lp"] else float("nan"),
        n_quarters=n,
        profitable=sum(q.ml_pnl > 0 for q in wf.results),
        beats_naive=sum(q.ml_pnl > q.naive_pnl for q in wf.results),
        mean_sharpe=sum(q.ml_sharpe for q in wf.results) / n if n else float("nan"),
    )
    return {"quarters": quarters, "equity": equity, "totals": tot}


def forecast_block(df: pd.DataFrame, wf, batt: BatteryConfig, trade: TradingConfig,
                   horizon: int, n_bins: int = 12) -> dict:
    """Forecast quality, pooled over every out-of-sample walk-forward prediction."""
    realised = forward_price_change(df, horizon).reindex(wf.forecast.index)
    ok = realised.notna()
    fc, rl = wf.forecast[ok], realised[ok]
    err = fc - rl
    nz = (fc != 0) & (rl != 0)
    bins = pd.qcut(fc, n_bins, duplicates="drop")
    binned = [{"forecast": float(fc[m].mean()), "realised": float(rl[m].mean()),
               "p10": float(rl[m].quantile(0.1)), "p90": float(rl[m].quantile(0.9)),
               "n": int(m.sum())}
              for m in (bins == b for b in bins.cat.categories)]

    labels = side_labels(df, batt, trade, horizon)
    sides = {}
    for side in SIDES:
        y = labels[side].reindex(wf.probs.index)
        m = y.notna()
        raw, cal = wf.probs.loc[m, f"{side}_raw"], wf.probs.loc[m, f"{side}_cal"]
        rep = calibration_report(y[m], raw, cal, side)
        curve = lambda p: [{"p": r.mean_predicted, "obs": r.observed, "n": int(r["count"])}
                           for _, r in reliability_curve(y[m], p).iterrows()]
        sides[side] = {
            "n": rep.n, "base_rate": rep.base_rate, "auc_raw": rep.auc_raw, "auc_cal": rep.auc_cal,
            "brier_raw": rep.brier_raw, "brier_cal": rep.brier_cal, "brier_base": rep.brier_base_rate,
            "ece_raw": rep.ece_raw, "ece_cal": rep.ece_cal,
            "curve_raw": curve(raw), "curve_cal": curve(cal),
        }
    return {
        "horizon": horizon, "horizon_hours": horizon * batt.settlement_period_hours,
        "n": int(len(fc)), "rmse": float(np.sqrt((err ** 2).mean())), "mae": float(err.abs().mean()),
        "rmse_persistence": float(np.sqrt((rl ** 2).mean())),   # persistence forecasts 0 change
        "corr": float(np.corrcoef(fc, rl)[0, 1]) if len(fc) > 2 else float("nan"),
        "direction_hit": float((np.sign(fc[nz]) == np.sign(rl[nz])).mean()) if nz.any() else float("nan"),
        "binned": binned, "sides": sides,
    }


def expectation_block(pnl: pd.Series, forecast: pd.Series, batt: BatteryConfig,
                      hours=EXPECT_HOURS, n_bins: int = 5) -> dict | None:
    """Near-term expectation: expected £ over the next N hours, given the latest state.

    Purely empirical and out-of-sample. Each historical period's *state* is (forecast
    quantile bin, 6-hour block of the day); its *outcome* is the strategy P&L actually
    realised over the following N hours. For the latest period we report the mean and the
    10/50/90th percentiles of the outcomes of all EARLIER periods in the same state — so
    the band is real dispersion, not a modelled distribution.
    """
    forecast = forecast.dropna()
    pnl = pnl.reindex(forecast.index).fillna(0.0)
    if len(forecast) < 200:
        return None
    pph = _periods_per_hour(batt)
    edges = np.unique(np.quantile(forecast, np.linspace(0, 1, n_bins + 1))[1:-1])
    fbin = np.searchsorted(edges, forecast.to_numpy(), side="right")
    block = np.asarray(forecast.index.hour) // 6
    last = len(forecast) - 1
    same = (fbin == fbin[last]) & (block == block[last])
    same[last] = False

    csum = np.concatenate([[0.0], np.cumsum(pnl.to_numpy())])
    out, n_used = [], 0
    for h in hours:
        n = int(h * pph)
        fwd = np.full(len(pnl), np.nan)
        if len(pnl) > n:                       # sum of pnl over t+1 .. t+n
            fwd[: len(pnl) - n] = csum[n + 1:] - csum[1: len(pnl) - n + 1]
        cell, allv = fwd[same & ~np.isnan(fwd)], fwd[~np.isnan(fwd)]
        if len(cell) < 20:
            return None
        n_used = len(cell)
        out.append({"hours": h, "mean": float(cell.mean()), "p10": float(np.quantile(cell, 0.1)),
                    "p50": float(np.quantile(cell, 0.5)), "p90": float(np.quantile(cell, 0.9)),
                    "uncond_mean": float(allv.mean()), "n": int(len(cell))})
    b = int(block[last])
    return {
        "state": {"as_of": to_ms(forecast.index[-1:])[0], "forecast_change": float(forecast.iloc[-1]),
                  "forecast_bin": int(fbin[last]) + 1, "n_bins": int(len(edges)) + 1,
                  "block": f"{b * 6:02d}:00–{b * 6 + 6:02d}:00 UTC", "n_analogues": int(n_used)},
        "horizons": out,
    }


def risk_block(risk_out: dict, n_bins: int = 41) -> dict:
    """Risk panel data from ``risk.compute`` (distribution, drawdown, sensitivity, regimes)."""
    res, df_test = risk_out["res"], risk_out["df_test"]
    pnl = res.period_pnl()
    lo, hi = np.quantile(pnl, [0.005, 0.995])
    if hi <= lo:
        lo, hi = float(pnl.min()) - 1.0, float(pnl.max()) + 1.0
    counts, edges = np.histogram(pnl.clip(lo, hi), bins=n_bins, range=(lo, hi))
    equity = res.equity_series() - res.starting_balance
    dd = (equity.cummax() - equity).resample("4h").max().dropna()
    regimes = risk_out["regimes"].to_dict("records")
    for r in regimes:
        r["short"] = REGIME_SHORT.get(r["regime"], r["regime"])
    return {
        "train_frac": risk_out["train_frac"], "periods": int(len(pnl)),
        "from": to_ms(df_test.index[:1])[0], "to": to_ms(df_test.index[-1:])[0],
        "metrics": risk_out["metrics"].as_dict(),
        "hist": {"edges": [float(e) for e in edges], "counts": [int(c) for c in counts],
                 "clipped": float(((pnl < lo) | (pnl > hi)).mean())},
        "drawdown": {"t": to_ms(dd.index), "dd": _round(dd, 0)},
        "sensitivity": [{"sigma": s, "pnl": p, "sharpe": sh} for s, p, sh in risk_out["sensitivity"]],
        "regimes": regimes,
    }


def build_history(df: pd.DataFrame, batt: BatteryConfig, trade: TradingConfig) -> dict:
    """All historical panels. Runs the real walk-forward and risk analysis (slow)."""
    import risk
    import robustness

    wf = robustness.walk_forward(df, batt, trade)
    if not wf.results:
        raise ValueError("not enough history for a single walk-forward quarter")
    risk_out = risk.compute(df, batt, trade)
    hist = {"from": to_ms(df.index[:1])[0], "to": to_ms(df.index[-1:])[0], "periods": int(len(df)),
            "market": market_block(df)}
    hist.update(performance_block(wf))
    hist["forecast"] = forecast_block(df, wf, batt, trade, robustness.HORIZON)
    hist["expectation"] = expectation_block(wf.pnl["ml"], wf.forecast, batt)
    hist["risk"] = risk_block(risk_out)
    return hist


# ------------------------------------------------------------------ live mode
def _merge_cache(path: Path, new_rows: list, keep_from: date) -> pd.DataFrame:
    """Merge freshly fetched rows into a CSV cache (latest fetch wins), trimmed to the window."""
    frames = []
    if path.exists():
        frames.append(pd.read_csv(path))
    if new_rows:
        frames.append(pd.DataFrame(new_rows))
    if not frames:
        return pd.DataFrame(columns=["StartTime"])
    out = pd.concat(frames, ignore_index=True).drop_duplicates("StartTime", keep="last")
    out = out[out["StartTime"] >= keep_from.isoformat()].sort_values("StartTime")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def fetch_live(days: int, today: date | None = None, cache_dir: Path = LIVE_DIR) -> pd.DataFrame:
    """Pull the last ``days`` of BMRS data (prices, demand, generation drivers), reusing a
    local cache and re-fetching only the most recent days (which may have been revised)."""
    import fetch_bmrs
    from data_pipeline import assemble_frames

    today = today or datetime.now(timezone.utc).date()
    start = today - timedelta(days=days)
    frames = {}
    for name, fn in (("prices", fetch_bmrs.fetch_system_prices), ("demand", fetch_bmrs.fetch_demand),
                     ("drivers", fetch_bmrs.fetch_generation)):
        path = cache_dir / f"{name}.csv"
        frm = start
        if path.exists():
            cached = pd.read_csv(path, usecols=["StartTime"])["StartTime"]
            cached = cached[cached >= start.isoformat()]
            # Only trust the cache if it reaches back to the start of the window.
            if len(cached) and cached.min()[:10] <= (start + timedelta(days=1)).isoformat():
                frm = max(start, date.fromisoformat(cached.max()[:10]) - timedelta(days=2))
        frames[name] = _merge_cache(path, fn(frm, today), start)
    return assemble_frames(frames["prices"], frames["demand"], frames["drivers"])


def build_live(df: pd.DataFrame, batt: BatteryConfig, trade: TradingConfig, horizon: int = 4,
               replay_days: int = 30, window_hours: int = 72,
               hist_capture: float | None = None) -> dict:
    """Replay the deployed heuristic over the most recent data and summarise it per hour.

    The regressor is fitted on everything BEFORE the replay window (purged of the last
    ``horizon`` labels) and is not refitted inside it, so every replayed decision is
    out-of-sample. "The market" is the hindsight LP optimum over the same replay window
    plus the naive time-of-day rule.
    """
    pph = _periods_per_hour(batt)
    feats = build_features(df)
    X = feats[active_feature_columns(feats)]
    valid = X.index[X.notna().all(axis=1)]
    n_replay = min(replay_days * 24 * pph, len(valid) // 2)
    train_idx, replay_idx = valid[:-n_replay], valid[-n_replay:]
    y = forward_price_change(df, horizon)
    tr = purge(train_idx, horizon)
    tr = tr[y.loc[tr].notna()]
    if len(tr) < 24 * pph * 7 or len(replay_idx) < 2 * pph:
        raise ValueError("not enough recent data for a live replay (need > ~2 weeks)")

    model = fit_regressor(X.loc[tr], y.loc[tr])
    dfr = df.loc[replay_idx]
    ssp, sbp = dfr["SystemSellPrice"], dfr["SystemBuyPrice"]
    forecast = pd.Series(model.predict(X.loc[replay_idx]), index=replay_idx)
    decisions = [decide(float(forecast.loc[t]), float(ssp.loc[t]), float(sbp.loc[t]), batt, trade)
                 for t in replay_idx]
    req = pd.Series([d.request_kwh for d in decisions], index=replay_idx)
    edge = pd.Series([d.expected_edge for d in decisions], index=replay_idx)

    sim = simulate(req, ssp, sbp, batt, trade)
    lp_sim = simulate(optimal_dispatch(dfr, batt, trade), ssp, sbp, batt, trade)
    naive_sim = simulate(benchmarks.naive_time_of_day(dfr, batt), ssp, sbp, batt, trade)
    pnl = pd.DataFrame({"ml": sim.period_pnl(), "lp": lp_sim.period_pnl(),
                        "naive": naive_sim.period_pnl()})
    pnl.iloc[0] = 0.0                      # first period only revalues the opening inventory
    soc = pd.Series(sim.soc_kwh, index=replay_idx)

    # Realised vs expected, per executed trade: the decision layer's own edge definition,
    # once with the forecast price change and once with the price actually seen h later.
    eff = batt.efficiency_one_way
    costs = trade.transaction_cost_per_mwh + batt.degradation_cost_per_mwh
    moved = soc.diff().fillna(soc.iloc[0] - batt.capacity_kwh * batt.soc_init)   # +charge / -discharge
    mwh = moved.abs() / 1000.0
    fut_sell = df["SystemSellPrice"].shift(-horizon).reindex(replay_idx)
    fut_buy = df["SystemBuyPrice"].shift(-horizon).reindex(replay_idx)
    real_edge = pd.Series(np.where(moved > 0, eff * fut_sell - sbp - costs,
                                   ssp - fut_buy / eff - costs), index=replay_idx)
    expected = (edge * mwh).where(moved != 0, 0.0)
    realised = (real_edge * mwh).where(moved != 0, 0.0)          # NaN until the future price exists

    hour = replay_idx.floor("h")
    hourly = pd.DataFrame({
        "pnl_ml": pnl["ml"].groupby(hour).sum(), "pnl_lp": pnl["lp"].groupby(hour).sum(),
        "pnl_naive": pnl["naive"].groupby(hour).sum(),
        "soc_frac": (soc / batt.capacity_kwh).groupby(hour).last(),
        "price": ssp.groupby(hour).mean(),
        "expected": expected.groupby(hour).sum(),
        "realised": realised.groupby(hour).sum(min_count=pph),    # blank if any leg is unknown
        "decision": moved.groupby(hour).last().map(_action),
    })
    roll_ml = hourly["pnl_ml"].rolling(24, min_periods=24).sum()
    roll_lp = hourly["pnl_lp"].rolling(24, min_periods=24).sum()
    hourly["capture24"] = (roll_ml / roll_lp).where(roll_lp > 0)
    win = hourly.iloc[-window_hours:].copy()
    for k in ("ml", "lp", "naive"):
        win[f"cum_{k}"] = win[f"pnl_{k}"].cumsum()
    hours = [dict(t=t, **row) for t, row in zip(to_ms(win.index), win.to_dict("records"))]

    last_t = replay_idx[-1]
    last_dec = decisions[-1]
    tot_ml, tot_lp = float(win["pnl_ml"].sum()), float(win["pnl_lp"].sum())
    live = {
        "as_of": to_ms([last_t])[0],
        "caveat": ("Uses BMRS outturn data. Prices and demand for a settlement period are "
                   "published only after it ends, so the latest period shown is the last one "
                   "with complete data and not every input was available at the decision "
                   "instant. This is a near-real-time replay, not an execution record."),
        "train_from": to_ms(tr[:1])[0], "train_to": to_ms(tr[-1:])[0],
        "replay_from": to_ms(replay_idx[:1])[0], "window_hours": int(len(win)),
        "replay_days": round(len(replay_idx) / (24 * pph)),
        "horizon_hours": horizon * batt.settlement_period_hours,
        "min_edge": trade.min_edge_per_mwh, "capacity_kwh": batt.capacity_kwh,
        "soc_min": batt.soc_min, "soc_max": batt.soc_max, "soc_init": batt.soc_init,
        "hist_capture": hist_capture,
        "latest": {
            "ssp": float(ssp.iloc[-1]), "forecast_change": float(forecast.iloc[-1]),
            # ``intent`` is what the signal asked for; ``decision`` is what the battery
            # could actually do once SoC / power limits were applied.
            "intent": _action(last_dec.request_kwh), "decision": _action(moved.iloc[-1]),
            "request_kwh": float(last_dec.request_kwh), "executed_kwh": float(moved.iloc[-1]),
            "expected_edge": float(last_dec.expected_edge),
            "soc_kwh": float(soc.iloc[-1]), "soc_frac": float(soc.iloc[-1] / batt.capacity_kwh),
        },
        "totals": {"ml": tot_ml, "lp": tot_lp, "naive": float(win["pnl_naive"].sum()),
                   "capture": tot_ml / tot_lp if tot_lp > 0 else float("nan"),
                   "capture24": float(win["capture24"].iloc[-1]) if len(win) else float("nan"),
                   "replay_ml": float(pnl["ml"].sum()), "replay_lp": float(pnl["lp"].sum()),
                   "replay_capture": float(pnl["ml"].sum() / pnl["lp"].sum())
                   if pnl["lp"].sum() > 0 else float("nan")},
        "hours": hours,
        "expectation": expectation_block(pnl["ml"], forecast, batt, n_bins=3),
    }
    return live


# ------------------------------------------------------------------ assembly
def _fingerprint(df: pd.DataFrame, batt: BatteryConfig, trade: TradingConfig) -> str:
    h = hashlib.sha256()
    h.update(str((CACHE_VERSION, df.shape, str(df.index[0]), str(df.index[-1]),
                  round(float(df["SystemSellPrice"].sum()), 2), batt, trade)).encode())
    for name in ("robustness.py", "risk.py", "calibration.py", "decision.py", "tuning.py",
                 "features.py", "labels.py", "simulate.py", "optimize.py", "forecasting.py"):
        h.update((ROOT / name).read_bytes())
    return h.hexdigest()


def cached_history(df, batt, trade, cache_path: Path, rebuild: bool = False) -> dict:
    """``build_history`` with a JSON cache keyed on the data + config + pipeline code."""
    fp = _fingerprint(df, batt, trade)
    if cache_path.exists() and not rebuild:
        cached = json.loads(cache_path.read_text())
        if cached.get("fingerprint") == fp:
            return cached["history"]
    history = clean(build_history(df, batt, trade))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"fingerprint": fp, "history": history}, allow_nan=False))
    return history


def assemble(history: dict | None, live: dict | None, batt: BatteryConfig, trade: TradingConfig,
             refresh_minutes: int | None = None, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    return clean({
        "meta": {
            "generated_at": int(now.timestamp() * 1000),
            "refresh_minutes": refresh_minutes if live else None,
            "battery": {k: getattr(batt, k) for k in (
                "capacity_kwh", "max_power_kw", "efficiency_one_way", "soc_min", "soc_max")},
            "costs_per_mwh": trade.transaction_cost_per_mwh + batt.degradation_cost_per_mwh,
        },
        "history": history, "live": live,
    })


def render(data: dict, template: Path = TEMPLATE) -> str:
    """Inline the data into the HTML template -> one self-contained document."""
    html = template.read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    refresh = data["meta"].get("refresh_minutes")
    tag = f'<meta http-equiv="refresh" content="{int(refresh) * 60}">' if refresh else ""
    for marker in ("/*__DATA__*/", "<!--__REFRESH__-->"):
        if html.count(marker) != 1:
            raise ValueError(f"template must contain {marker!r} exactly once")
    return html.replace("<!--__REFRESH__-->", tag).replace("/*__DATA__*/", payload)


def build(out: Path, live: bool = False, live_days: int = 120, window_hours: int = 72,
          refresh_minutes: int | None = None, rebuild: bool = False,
          skip_history: bool = False) -> dict:
    from data_pipeline import assemble_market_data

    batt, trade = load_battery_config(), load_trading_config()
    history = None
    if not skip_history:
        try:
            df = assemble_market_data()
        except FileNotFoundError as exc:
            print(f"[history] skipped — {exc}")
        else:
            print(f"[history] {len(df):,} periods {df.index[0]} -> {df.index[-1]}")
            history = cached_history(df, batt, trade, out.parent / "history_cache.json", rebuild)
    live_block = None
    if live:
        df_live = fetch_live(live_days)
        print(f"[live] {len(df_live):,} periods {df_live.index[0]} -> {df_live.index[-1]}")
        live_block = build_live(
            df_live, batt, trade, window_hours=window_hours,
            hist_capture=history["totals"]["capture"] if history else None)
    data = assemble(history, live_block, batt, trade, refresh_minutes)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(data), encoding="utf-8")
    out.with_name("dashboard_data.json").write_text(json.dumps(data, allow_nan=False))
    print(f"wrote {out}  ({out.stat().st_size / 1024:,.0f} KB)")
    return data


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT_DIR / "dashboard.html")
    p.add_argument("--live", action="store_true", help="add the live view (fetches recent BMRS data)")
    p.add_argument("--live-days", type=int, default=120, help="recent days to fetch for live mode")
    p.add_argument("--window-hours", type=int, default=72, help="hours shown in the live view")
    p.add_argument("--every", type=int, metavar="MIN",
                   help="with --live: regenerate every MIN minutes until interrupted")
    p.add_argument("--rebuild", action="store_true", help="ignore the cached historical block")
    p.add_argument("--skip-history", action="store_true", help="live view only")
    a = p.parse_args()
    if a.every and not a.live:
        p.error("--every requires --live")
    while True:
        try:
            build(a.out, a.live, a.live_days, a.window_hours, a.every, a.rebuild, a.skip_history)
        except Exception as exc:  # noqa: BLE001 - a scheduled run must survive one bad fetch
            if not a.every:
                raise
            print(f"[{datetime.now(timezone.utc):%H:%M}] build failed, will retry: {exc}")
        if not a.every:
            break
        a.rebuild = False
        time.sleep(a.every * 60)


if __name__ == "__main__":
    main()
