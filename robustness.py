"""Stage 4/5 — multi-regime robustness via expanding-window walk-forward.

One 3-month backtest proves nothing. Here we walk forward across every calendar quarter
in the dataset: for each test quarter, train on ALL data before it (expanding window),
then evaluate out-of-sample on the quarter. This exposes how the strategy holds up across
seasons and price regimes — the credibility upgrade over a single window.

The forecast horizon is fixed (tuning.sweep selects h=4 consistently); re-running the
full GridSearch sweep per quarter would be prohibitive, so we use the fast single-fit
regressor. Each quarter reports commercial + risk metrics for the ML strategy, the
perfect-foresight myopic reference and the naive baseline, plus aggregate stats and plots.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import benchmarks
from optimize import optimal_dispatch
from config import load_battery_config, load_trading_config
from data_pipeline import assemble_market_data
from evaluate import evaluate
from features import active_feature_columns, build_features
from forecasting import fit_regressor
from labels import forward_price_change
from simulate import simulate
from strategy import forecast_requests
from calibration import evaluate_calibration, purge
from tuning import DEFAULT_MIN_EDGES, tune_confidence, tune_min_edge, with_min_edge

HORIZON = 4
MIN_TRAIN_PERIODS = 48 * 60  # need ~2 months of history before the first test quarter
# Calibration/tuning window for confidence sizing: the most recent slice of the history
# BEFORE each test quarter (never the quarter itself).
CAL_FRAC, CAL_MAX_PERIODS = 0.25, 48 * 90


@dataclass
class QuarterResult:
    quarter: str
    periods: int
    ml_pnl: float
    ml_sharpe: float
    ml_maxdd: float
    ml_var95: float
    lp_pnl: float        # LP perfect-foresight optimum — the TRUE upper bound
    myopic_pnl: float    # myopic perfect-foresight reference
    naive_pnl: float
    capture: float       # ml_pnl / lp_pnl (share of the achievable optimum)
    # Issue #15 — calibrated confidence sizing (all tuned on pre-quarter history only).
    conf_pnl: float = float("nan")       # always-on: best active ramp from validation
    conf_sharpe: float = float("nan")
    conf_maxdd: float = float("nan")
    conf_mwh: float = float("nan")
    ml_mwh: float = float("nan")
    sel_pnl: float = float("nan")        # what validation would actually deploy
    conf_selected: bool = False          # did validation prefer confidence sizing?
    conf_ramp: str = ""
    brier_raw: float = float("nan")      # mean of the two sides, on the test quarter
    brier_cal: float = float("nan")
    ece_raw: float = float("nan")
    ece_cal: float = float("nan")
    # Validation-tuned min_edge_per_mwh (tuned on pre-quarter history only).
    gate: float = float("nan")           # the gate validation chose for this quarter
    gate_pnl: float = float("nan")
    gate_sharpe: float = float("nan")
    gate_maxdd: float = float("nan")
    gate_mwh: float = float("nan")
    # DIAGNOSTIC ONLY: out-of-sample P&L of every FIXED gate on this quarter. Never used
    # to choose anything (that would be tuning on test) — it shows how flat the choice is.
    gate_grid_pnl: dict = field(default_factory=dict)


@dataclass
class WalkForward:
    """Everything the walk-forward produced, out-of-sample, for reuse (dashboard.py).

    ``pnl``: per-period P&L (£) by strategy over all test quarters, with the first period
    of each quarter zeroed (it only revalues the identical opening inventory), so a cumsum
    is a continuous equity curve. ``forecast``: the regressor's forecast price change.
    ``probs``: raw and calibrated P(trade pays) for both sides.
    """
    results: list
    pnl: pd.DataFrame
    forecast: pd.Series
    probs: pd.DataFrame


def _piece(sim) -> pd.Series:
    piece = sim.period_pnl().copy()
    if len(piece):
        piece.iloc[0] = 0.0
    return piece


def run():
    batt, trade = load_battery_config(), load_trading_config()
    wf = walk_forward(assemble_market_data(), batt, trade)
    _report(wf.results)
    _report_confidence(wf.results)
    _report_gate(wf.results, trade.min_edge_per_mwh)
    _plot(wf.results, wf.pnl)
    return wf.results


def walk_forward(df: pd.DataFrame, batt, trade) -> WalkForward:
    """Expanding-window walk-forward over every calendar quarter of ``df``."""
    feats = build_features(df)
    cols = active_feature_columns(feats)
    X = feats[cols]
    valid = X.notna().all(axis=1)
    X, dfv = X[valid], df[valid]
    y = forward_price_change(df, HORIZON)

    quarters = dfv.index.tz_localize(None).to_period("Q")
    results: list[QuarterResult] = []
    pnl_pieces, forecast_pieces, prob_pieces = [], [], []

    for q in quarters.unique():
        test_mask = quarters == q
        test_idx = dfv.index[test_mask]
        prior_idx = dfv.index[dfv.index < test_idx[0]]
        # Purge: the last HORIZON labels before the quarter are built from prices inside it.
        train_idx = purge(prior_idx, HORIZON)
        train_idx = train_idx[y.loc[train_idx].notna()]
        if len(train_idx) < MIN_TRAIN_PERIODS:
            continue  # not enough history yet

        model = fit_regressor(X.loc[train_idx], y.loc[train_idx])
        dft = dfv.loc[test_idx]
        ssp, sbp = dft["SystemSellPrice"], dft["SystemBuyPrice"]

        forecast = pd.Series(model.predict(X.loc[test_idx]), index=test_idx)
        ml_sim = simulate(forecast_requests(forecast, dft, batt, trade), ssp, sbp, batt, trade)
        ml = evaluate(ml_sim, batt)
        lp_sim = simulate(optimal_dispatch(dft, batt, trade), ssp, sbp, batt, trade)
        lp = evaluate(lp_sim, batt)
        myopic_sim = simulate(benchmarks.perfect_foresight_myopic(dft, batt, trade, HORIZON),
                              ssp, sbp, batt, trade)
        myopic = evaluate(myopic_sim, batt)
        naive_sim = simulate(benchmarks.naive_time_of_day(dft, batt), ssp, sbp, batt, trade)
        naive = evaluate(naive_sim, batt)

        # Calibrated confidence sizing. Split the PRE-quarter history chronologically:
        # older part fits the classifiers, the most recent part calibrates them and tunes
        # the probability->size ramp. The forecast itself is the SAME regressor as the
        # heuristic (fit on all prior data), so the comparison isolates the sizing.
        n_cal = min(int(len(prior_idx) * CAL_FRAC), CAL_MAX_PERIODS)
        tuned = tune_confidence(df, X, batt, trade, prior_idx[:-n_cal], prior_idx[-n_cal:],
                                HORIZON)
        pc, pd_ = tuned.model.predict(X.loc[test_idx])
        conf_sim = simulate(forecast_requests(forecast, dft, batt, trade,
                                              prob_charge=pc, prob_discharge=pd_,
                                              confidence=tuned.best_active),
                            ssp, sbp, batt, trade)
        conf = evaluate(conf_sim, batt)
        selected = tuned.selected is not None
        reports, _ = evaluate_calibration(tuned.model, df, X, batt, trade, test_idx, HORIZON)
        mean = lambda k: sum(getattr(r, k) for r in reports.values()) / len(reports)

        # Validation-tuned gate: same split of the pre-quarter history, same forecast on
        # the quarter itself — only min_edge_per_mwh differs from the heuristic.
        gate, _ = tune_min_edge(df, X, batt, trade, prior_idx[:-n_cal], prior_idx[-n_cal:],
                                HORIZON)
        gate_sim = simulate(forecast_requests(forecast, dft, batt, with_min_edge(trade, gate)),
                            ssp, sbp, batt, trade)
        gm = evaluate(gate_sim, batt)
        grid_pnl = {e: evaluate(simulate(
            forecast_requests(forecast, dft, batt, with_min_edge(trade, e)),
            ssp, sbp, batt, trade), batt).total_pnl for e in DEFAULT_MIN_EDGES}

        results.append(QuarterResult(
            quarter=str(q), periods=len(test_idx),
            ml_pnl=ml.total_pnl, ml_sharpe=ml.sharpe_annualised, ml_maxdd=ml.max_drawdown,
            ml_var95=ml.var_95_per_period, lp_pnl=lp.total_pnl, myopic_pnl=myopic.total_pnl,
            naive_pnl=naive.total_pnl,
            capture=(ml.total_pnl / lp.total_pnl) if lp.total_pnl > 0 else float("nan"),
            conf_pnl=conf.total_pnl, conf_sharpe=conf.sharpe_annualised,
            conf_maxdd=conf.max_drawdown, conf_mwh=conf.throughput_mwh,
            ml_mwh=ml.throughput_mwh,
            sel_pnl=conf.total_pnl if selected and tuned.selected == tuned.best_active
            else ml.total_pnl,
            conf_selected=selected,
            conf_ramp=f"{tuned.best_active.p_min:.1f}-{tuned.best_active.p_full:.1f}",
            brier_raw=mean("brier_raw"), brier_cal=mean("brier_cal"),
            ece_raw=mean("ece_raw"), ece_cal=mean("ece_cal"),
            gate=gate, gate_pnl=gm.total_pnl, gate_sharpe=gm.sharpe_annualised,
            gate_maxdd=gm.max_drawdown, gate_mwh=gm.throughput_mwh, gate_grid_pnl=grid_pnl,
        ))
        # Per-period P&L by strategy; cumsum across quarters gives a continuous curve.
        pnl_pieces.append(pd.DataFrame({
            "ml": _piece(ml_sim), "conf": _piece(conf_sim), "lp": _piece(lp_sim),
            "myopic": _piece(myopic_sim), "naive": _piece(naive_sim)}))
        forecast_pieces.append(forecast)
        rc, rd = tuned.model.predict(X.loc[test_idx], calibrated=False)
        prob_pieces.append(pd.DataFrame({"charge_raw": rc, "charge_cal": pc,
                                         "discharge_raw": rd, "discharge_cal": pd_}))

    cat = lambda pieces, empty: pd.concat(pieces).sort_index() if pieces else empty
    return WalkForward(
        results,
        cat(pnl_pieces, pd.DataFrame(columns=["ml", "conf", "lp", "myopic", "naive"])),
        cat(forecast_pieces, pd.Series(dtype=float)),
        cat(prob_pieces, pd.DataFrame(columns=["charge_raw", "charge_cal",
                                               "discharge_raw", "discharge_cal"])))


def _report(results):
    print(f"\nWalk-forward by quarter (expanding window, horizon={HORIZON}):\n")
    hdr = f"{'quarter':>8}{'periods':>8}{'ML P&L':>10}{'Sharpe':>8}{'MaxDD':>8}" \
          f"{'LP opt':>10}{'myopic':>10}{'naive':>9}{'capture':>9}"
    print(hdr)
    for r in results:
        print(f"{r.quarter:>8}{r.periods:>8}{r.ml_pnl:>10,.0f}{r.ml_sharpe:>8.2f}"
              f"{r.ml_maxdd:>8.2%}{r.lp_pnl:>10,.0f}{r.myopic_pnl:>10,.0f}"
              f"{r.naive_pnl:>9,.0f}{r.capture:>9.0%}")

    if not results:
        print("(no quarters with enough history)")
        return
    ml_total = sum(r.ml_pnl for r in results)
    lp_total = sum(r.lp_pnl for r in results)
    beats_naive = sum(r.ml_pnl > r.naive_pnl for r in results)
    profitable = sum(r.ml_pnl > 0 for r in results)
    print(f"\nAggregate over {len(results)} quarters:")
    print(f"  ML total P&L            £{ml_total:,.0f}")
    print(f"  LP optimum (ceiling)    £{lp_total:,.0f}")
    print(f"  Capture vs LP optimum   {ml_total / lp_total:.0%}" if lp_total else "")
    print(f"  Profitable quarters     {profitable}/{len(results)}")
    print(f"  Beats naive             {beats_naive}/{len(results)}")
    print(f"  Mean quarter Sharpe     {sum(r.ml_sharpe for r in results) / len(results):.2f}")
    print(f"  Worst quarter P&L       £{min(r.ml_pnl for r in results):,.0f}")


def _report_confidence(results):
    """Honest before/after for issue #15: heuristic vs calibrated confidence sizing."""
    if not results:
        return
    print("\nCalibrated confidence sizing vs heuristic (same forecast; ramp + calibration "
          "tuned on pre-quarter history only):\n")
    print(f"{'quarter':>8}{'heur P&L':>10}{'conf P&L':>10}{'delta':>9}{'heur Sh':>9}{'conf Sh':>9}"
          f"{'heur DD':>9}{'conf DD':>9}{'heur MWh':>9}{'conf MWh':>9}{'ramp':>9}{'val picks':>10}"
          f"{'Brier raw':>10}{'Brier cal':>10}")
    for r in results:
        print(f"{r.quarter:>8}{r.ml_pnl:>10,.0f}{r.conf_pnl:>10,.0f}{r.conf_pnl - r.ml_pnl:>9,.0f}"
              f"{r.ml_sharpe:>9.2f}{r.conf_sharpe:>9.2f}{r.ml_maxdd:>9.2%}{r.conf_maxdd:>9.2%}"
              f"{r.ml_mwh:>9,.0f}{r.conf_mwh:>9,.0f}{r.conf_ramp:>9}"
              f"{'conf' if r.conf_selected else 'heur':>10}{r.brier_raw:>10.4f}{r.brier_cal:>10.4f}")
    n = len(results)
    ml, conf, sel = (sum(getattr(r, k) for r in results) for k in ("ml_pnl", "conf_pnl", "sel_pnl"))
    lp = sum(r.lp_pnl for r in results)
    ml_mwh, conf_mwh = sum(r.ml_mwh for r in results), sum(r.conf_mwh for r in results)
    print(f"\nAggregate over {n} quarters:")
    print(f"  Heuristic               £{ml:>9,.0f}   capture {ml / lp:.1%}   "
          f"mean Sharpe {sum(r.ml_sharpe for r in results) / n:.2f}   "
          f"worst DD {max(r.ml_maxdd for r in results):.2%}   £/MWh {ml / ml_mwh:.2f}")
    print(f"  Conf. sizing (always)   £{conf:>9,.0f}   capture {conf / lp:.1%}   "
          f"mean Sharpe {sum(r.conf_sharpe for r in results) / n:.2f}   "
          f"worst DD {max(r.conf_maxdd for r in results):.2%}   £/MWh {conf / conf_mwh:.2f}")
    print(f"  Conf. sizing (val-gated) £{sel:>8,.0f}   capture {sel / lp:.1%}   "
          f"(confidence sizing deployed in {sum(r.conf_selected for r in results)}/{n} quarters)")
    print(f"  Conf. beats heuristic   {sum(r.conf_pnl > r.ml_pnl for r in results)}/{n} quarters on P&L, "
          f"{sum(r.conf_sharpe > r.ml_sharpe for r in results)}/{n} on Sharpe, "
          f"{sum(r.conf_maxdd < r.ml_maxdd for r in results)}/{n} on drawdown")
    print(f"  Brier (mean of sides)   raw {sum(r.brier_raw for r in results) / n:.4f} -> "
          f"calibrated {sum(r.brier_cal for r in results) / n:.4f}   "
          f"ECE raw {sum(r.ece_raw for r in results) / n:.4f} -> "
          f"calibrated {sum(r.ece_cal for r in results) / n:.4f}   "
          f"(calibration improves Brier in "
          f"{sum(r.brier_cal < r.brier_raw for r in results)}/{n} quarters)")


def _report_gate(results, configured: float):
    """Honest before/after: configured min_edge_per_mwh vs a validation-tuned one."""
    if not results:
        return
    print(f"\nValidation-tuned min_edge_per_mwh vs the configured £{configured:.0f}/MWh "
          "(same forecast; gate tuned on pre-quarter history only):\n")
    print(f"{'quarter':>8}{'gate £':>8}{'fixed P&L':>11}{'tuned P&L':>11}{'delta':>9}"
          f"{'fixed Sh':>10}{'tuned Sh':>10}{'fixed DD':>10}{'tuned DD':>10}"
          f"{'fixed MWh':>11}{'tuned MWh':>11}")
    for r in results:
        print(f"{r.quarter:>8}{r.gate:>8.0f}{r.ml_pnl:>11,.0f}{r.gate_pnl:>11,.0f}"
              f"{r.gate_pnl - r.ml_pnl:>9,.0f}{r.ml_sharpe:>10.2f}{r.gate_sharpe:>10.2f}"
              f"{r.ml_maxdd:>10.2%}{r.gate_maxdd:>10.2%}{r.ml_mwh:>11,.0f}{r.gate_mwh:>11,.0f}")
    n = len(results)
    ml, gp, lp = (sum(getattr(r, k) for r in results) for k in ("ml_pnl", "gate_pnl", "lp_pnl"))
    print(f"\nAggregate over {n} quarters:")
    print(f"  Configured gate         £{ml:>9,.0f}   capture {ml / lp:.1%}   "
          f"mean Sharpe {sum(r.ml_sharpe for r in results) / n:.2f}   "
          f"£/MWh {ml / sum(r.ml_mwh for r in results):.2f}")
    print(f"  Validation-tuned gate   £{gp:>9,.0f}   capture {gp / lp:.1%}   "
          f"mean Sharpe {sum(r.gate_sharpe for r in results) / n:.2f}   "
          f"£/MWh {gp / sum(r.gate_mwh for r in results):.2f}")
    print(f"  Tuned beats configured  {sum(r.gate_pnl > r.ml_pnl for r in results)}/{n} quarters on P&L, "
          f"{sum(r.gate_sharpe > r.ml_sharpe for r in results)}/{n} on Sharpe; "
          f"gate changed from the default in {sum(r.gate != configured for r in results)}/{n}")
    print("\n  Diagnostic only (NOT a selection — choosing from this table would be tuning on "
          "test):\n  out-of-sample total P&L if one fixed gate had been used in every quarter")
    for e in sorted(results[0].gate_grid_pnl):
        tot = sum(r.gate_grid_pnl[e] for r in results)
        print(f"    gate £{e:>4.0f}/MWh   £{tot:>9,.0f}   capture {tot / lp:.1%}"
              f"{'   <- configured' if e == configured else ''}")


def _plot(results, pnl):
    if not results:
        return
    from pathlib import Path
    figdir = Path(__file__).resolve().parent / "figs"
    figdir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    quarters = [r.quarter for r in results]
    ax[0].bar(quarters, [r.ml_pnl for r in results], color="steelblue", label="ML")
    ax[0].plot(quarters, [r.conf_pnl for r in results], "D-", color="#0b6b5f",
               label="ML + calibrated conf. sizing")
    ax[0].plot(quarters, [r.lp_pnl for r in results], "o--", color="green", label="LP optimum")
    ax[0].plot(quarters, [r.myopic_pnl for r in results], "^:", color="darkorange", label="perfect (myopic)")
    ax[0].plot(quarters, [r.naive_pnl for r in results], "s--", color="grey", label="naive")
    ax[0].axhline(0, color="black", lw=0.8)
    ax[0].set_title(f"Out-of-sample P&L by quarter (walk-forward, h={HORIZON})")
    ax[0].set_ylabel("P&L (£)")
    ax[0].tick_params(axis="x", rotation=45)
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)

    equity = pnl.cumsum()
    ax[1].plot(equity.index, equity["ml"].values, color="steelblue", label="ML heuristic")
    ax[1].plot(equity.index, equity["conf"].values, color="#0b6b5f",
               label="ML + calibrated conf. sizing")
    ax[1].legend()
    ax[1].set_title("Cumulative ML P&L across regimes")
    ax[1].set_ylabel("Cumulative P&L (£)")
    ax[1].grid(True, alpha=0.3)

    fig.tight_layout()
    out = figdir / "robustness_walkforward.png"
    fig.savefig(out, dpi=110)
    print(f"\nSaved plot -> {out}")


if __name__ == "__main__":
    run()
