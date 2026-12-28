"""Stage 3 tuning — choose the forecast horizon and trade-sizing on a VALIDATION window.

A battery arbitrages the daily price swing, so a 1-period-ahead forecast is the wrong
lever — the horizon has to reach far enough to see a trough-to-peak move. We select the
horizon (and the confidence-sizing scale) by commercial P&L on a held-out *validation*
slice that sits between train and test. The test window is never touched here, so the
final backtest stays honest.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

from config import BatteryConfig, TradingConfig
from decision import ConfidenceSizing
from evaluate import evaluate
from features import active_feature_columns
from calibration import ConfidenceModel, fit_confidence_model, purge
from forecasting import fit_regressor
from labels import forward_price_change
from simulate import simulate
from strategy import forecast_requests

DEFAULT_HORIZONS = [1, 2, 4, 8, 12, 16, 24]      # 30 min … 12 h ahead
DEFAULT_SIZE_SCALES = [0.0, 10.0, 30.0]           # 0 = all-or-nothing; else £/MWh ramp
# Candidate values for the commercial gate ``min_edge_per_mwh`` (£/MWh net of costs).
# 0 = trade any positive expected edge; larger = only act on stronger signals.
DEFAULT_MIN_EDGES = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]


def with_min_edge(trade: TradingConfig, min_edge: float) -> TradingConfig:
    """Copy of the trading config with a different gate (the config itself is frozen)."""
    return replace(trade, min_edge_per_mwh=float(min_edge))

# Confidence-sizing grid: (p_min, p_full) ramps. p_full == p_min is a pure probability
# gate; p_min = 0 with p_full = 1 is "size = probability". None (no confidence sizing, i.e.
# the existing heuristic) is always a candidate, so validation is free to reject the idea.
DEFAULT_CONFIDENCE_GRID = [None] + [
    ConfidenceSizing(p_min, p_full)
    for p_min in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6)
    for p_full in sorted({p_min, 0.6, 0.8, 1.0})
    if p_full >= p_min and p_full > 0.0
]


@dataclass
class SweepRow:
    horizon: int
    size_scale: float
    total_pnl: float
    sharpe: float
    n_trades: int
    min_edge: float = float("nan")       # the gate this row was run with (£/MWh)


def sweep(df: pd.DataFrame, feats: pd.DataFrame, batt: BatteryConfig, trade: TradingConfig,
          train_idx: pd.Index, val_idx: pd.Index,
          horizons=DEFAULT_HORIZONS, size_scales=DEFAULT_SIZE_SCALES, min_edges=None):
    """Return ``(best_row, all_rows)`` ranked by validation P&L. One quick RF fit per
    horizon (sizing and the edge gate are applied at decision time, so need no refit).

    ``min_edges`` adds the commercial gate to the grid; None keeps the configured
    ``trade.min_edge_per_mwh`` only (the previous behaviour). The configured value is
    always included, so a tuned gate can be compared with the default on the same rows.
    """
    edges = [trade.min_edge_per_mwh] if min_edges is None else \
        sorted(set(float(e) for e in min_edges) | {float(trade.min_edge_per_mwh)})
    X_all = feats[active_feature_columns(feats)]
    rows: list[SweepRow] = []

    for h in horizons:
        y = forward_price_change(df, h)
        valid = X_all.notna().all(axis=1) & y.notna()
        tr = purge(train_idx, h)             # labels must not reach into validation
        tr = tr[valid.loc[tr]]
        model = fit_regressor(X_all.loc[tr], y.loc[tr])

        vi = val_idx[X_all.loc[val_idx].notna().all(axis=1)]
        Xval, dval = X_all.loc[vi], df.loc[vi]
        ssp, sbp = dval["SystemSellPrice"], dval["SystemBuyPrice"]
        forecast = pd.Series(model.predict(Xval), index=vi)
        for s in size_scales:
            for e in edges:
                req = forecast_requests(forecast, dval, batt, with_min_edge(trade, e), size_scale=s)
                m = evaluate(simulate(req, ssp, sbp, batt, trade), batt)
                rows.append(SweepRow(h, s, m.total_pnl, m.sharpe_annualised, m.n_trades, e))

    rows.sort(key=lambda r: r.total_pnl, reverse=True)
    return rows[0], rows


@dataclass
class ConfidenceRow:
    confidence: ConfidenceSizing | None   # None = heuristic without confidence sizing
    total_pnl: float
    sharpe: float
    max_drawdown: float
    n_trades: int
    throughput_mwh: float


def sweep_confidence(forecast: pd.Series, df: pd.DataFrame,
                     prob_charge: pd.Series, prob_discharge: pd.Series,
                     batt: BatteryConfig, trade: TradingConfig, size_scale: float = 0.0,
                     grid=DEFAULT_CONFIDENCE_GRID):
    """Choose the probability->size ramp by commercial P&L on a VALIDATION slice.

    Everything passed in must be out-of-sample for that slice: ``forecast`` from a
    regressor fitted before it, the probabilities from a classifier fitted before it and a
    calibration map fitted on an EARLIER part of validation (so the ramp is not tuned on
    the very rows the map was fitted to). Nothing is refitted here. Returns
    ``(best_row, all_rows)`` ranked by P&L; ties keep the earlier (simpler) grid entry, and
    the no-confidence baseline is first in the default grid, so confidence sizing has to
    strictly beat the heuristic on validation to be selected.
    """
    df = df.loc[forecast.index]
    ssp, sbp = df["SystemSellPrice"], df["SystemBuyPrice"]
    rows: list[ConfidenceRow] = []
    for conf in grid:
        req = forecast_requests(forecast, df, batt, trade, size_scale=size_scale,
                                prob_charge=prob_charge, prob_discharge=prob_discharge,
                                confidence=conf)
        m = evaluate(simulate(req, ssp, sbp, batt, trade), batt)
        rows.append(ConfidenceRow(conf, m.total_pnl, m.sharpe_annualised, m.max_drawdown,
                                  m.n_trades, m.throughput_mwh))
    ranked = sorted(rows, key=lambda r: r.total_pnl, reverse=True)   # stable sort
    return ranked[0], ranked


@dataclass
class ConfidenceTuning:
    """Outcome of tuning confidence sizing strictly inside pre-test history."""
    model: ConfidenceModel                 # base clf on fit window, map on the full cal window
    selected: ConfidenceSizing | None      # what validation picks (None = keep the heuristic)
    best_active: ConfidenceSizing          # best ramp that actually uses the probability
    rows: list                             # ranked ConfidenceRow, calibrated probabilities
    baseline_pnl: float                    # heuristic P&L on the tuning slice
    tune_periods: int


def tune_confidence(df: pd.DataFrame, X: pd.DataFrame, batt: BatteryConfig,
                    trade: TradingConfig, fit_idx: pd.Index, cal_idx: pd.Index,
                    horizon: int, size_scale: float = 0.0,
                    grid=DEFAULT_CONFIDENCE_GRID) -> ConfidenceTuning:
    """Calibrate and tune confidence sizing without touching anything after ``cal_idx``.

    ``fit_idx`` (earlier) trains the regressor and the base classifiers. ``cal_idx`` (the
    validation window, later) is cut in two chronological halves:
        first half  -> fit the calibration map (method chosen inside it)
        second half -> tune the probability->size ramp on calibrated out-of-sample scores
    so the ramp is never tuned on rows the map was fitted to. The returned model has its
    map refitted on ALL of ``cal_idx`` (same base classifiers, same method) for use on the
    following, unseen window.
    """
    half = len(cal_idx) // 2
    cal_a, cal_b = cal_idx[:half], cal_idx[half:]

    y = forward_price_change(df, horizon)
    fit_p = purge(fit_idx, horizon)
    fit_p = fit_p[y.loc[fit_p].notna()]
    reg = fit_regressor(X.loc[fit_p], y.loc[fit_p])
    forecast = pd.Series(reg.predict(X.loc[cal_b]), index=cal_b)

    tune_model = fit_confidence_model(df, X, batt, trade, fit_idx, cal_a, horizon)
    best, rows = sweep_confidence(forecast, df, *tune_model.predict(X.loc[cal_b]),
                                  batt, trade, size_scale, grid)
    active = next(r for r in rows if r.confidence is not None)
    baseline = next(r for r in rows if r.confidence is None)

    final = fit_confidence_model(
        df, X, batt, trade, fit_idx, cal_idx, horizon,
        method={s: m.method for s, m in tune_model.sides.items()},
        base_models={s: m.clf for s, m in tune_model.sides.items()})
    return ConfidenceTuning(final, best.confidence, active.confidence,
                            rows, baseline.total_pnl, len(cal_b))


@dataclass
class MinEdgeRow:
    min_edge: float
    total_pnl: float
    sharpe: float
    max_drawdown: float
    n_trades: int
    throughput_mwh: float


def tune_min_edge(df: pd.DataFrame, X: pd.DataFrame, batt: BatteryConfig, trade: TradingConfig,
                  fit_idx: pd.Index, cal_idx: pd.Index, horizon: int,
                  size_scale: float = 0.0, grid=DEFAULT_MIN_EDGES):
    """Choose ``min_edge_per_mwh`` by P&L on a validation window, with the horizon fixed.

    The regressor is fitted on ``fit_idx`` (earlier, purged of its last ``horizon``
    labels) and the gate is swept on ``cal_idx`` (later); nothing after ``cal_idx`` is
    read. The configured gate is always a candidate and wins ties, so the default is only
    replaced when another value is strictly better on validation. Returns
    ``(best_min_edge, rows)`` with rows in grid order.
    """
    if len(fit_idx) and len(cal_idx) and fit_idx[-1] >= cal_idx[0]:
        raise ValueError("fit window must end before the validation window starts")
    y = forward_price_change(df, horizon)
    fit_p = purge(fit_idx, horizon)
    fit_p = fit_p[y.loc[fit_p].notna()]
    reg = fit_regressor(X.loc[fit_p], y.loc[fit_p])
    forecast = pd.Series(reg.predict(X.loc[cal_idx]), index=cal_idx)
    dfc = df.loc[cal_idx]
    ssp, sbp = dfc["SystemSellPrice"], dfc["SystemBuyPrice"]

    default = float(trade.min_edge_per_mwh)
    rows = []
    for e in sorted(set(float(g) for g in grid) | {default}):
        req = forecast_requests(forecast, dfc, batt, with_min_edge(trade, e), size_scale=size_scale)
        m = evaluate(simulate(req, ssp, sbp, batt, trade), batt)
        rows.append(MinEdgeRow(e, m.total_pnl, m.sharpe_annualised, m.max_drawdown,
                               m.n_trades, m.throughput_mwh))
    best = max(rows, key=lambda r: (r.total_pnl, r.min_edge == default))
    return best.min_edge, rows
