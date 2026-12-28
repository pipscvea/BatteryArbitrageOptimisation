"""Stage 1-5 orchestrator — the honest, out-of-sample backtest.

Three-way chronological split: train | validation | test.
  * Stage 1 forecast + Stage 3 decision are TUNED on validation (horizon & trade sizing),
    never on test (see tuning.py).
  * the final model is refit on train+validation, then evaluated ONLY on the unseen test
    window, alongside a perfect-foresight *myopic* reference and a naive baseline.
The headline is commercial value after costs and risk, not forecast accuracy.

Requires the market CSVs — fetch them with ``python fetch_bmrs.py`` (see README). The
plumbing is verified independently on synthetic data in tests/.
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import roc_auc_score

from config import load_battery_config, load_trading_config
from data_pipeline import assemble_market_data
from features import active_feature_columns, build_features
from labels import forward_price_change, tradeable_move, forward_price_path
from forecasting import train_regressor, train_classifier, feature_importances, fit_path_regressor
from strategy import model_requests
from mpc import mpc_requests, diurnal_climatology
from simulate import simulate
from evaluate import evaluate
from tuning import DEFAULT_MIN_EDGES, sweep, tune_confidence, with_min_edge
from calibration import evaluate_calibration, print_reports, purge
from optimize import optimal_dispatch
import benchmarks

TRAIN_FRAC, VAL_FRAC = 0.6, 0.2  # remainder is test
MPC_WINDOW, MPC_REPLAN = 48, 12  # 1-day lookahead, re-plan every 6 h


def three_way_split(index: pd.Index):
    n = len(index)
    a, b = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
    return index[:a], index[a:b], index[b:]


def run():
    batt, trade = load_battery_config(), load_trading_config()
    df = assemble_market_data()
    feats = build_features(df)
    cols = active_feature_columns(feats)
    valid_idx = feats.index[feats[cols].notna().all(axis=1)]
    train_idx, val_idx, test_idx = three_way_split(valid_idx)

    # Stage 3 tuning on validation (never on test).
    # The gate (min_edge_per_mwh) is swept jointly with horizon and sizing. ``best`` keeps
    # the CONFIGURED gate (the deployed strategy, comparable with earlier results);
    # ``best_gate`` is the overall validation winner, reported alongside it on test.
    best_gate, rows = sweep(df, feats, batt, trade, train_idx, val_idx,
                            min_edges=DEFAULT_MIN_EDGES)
    best = next(r for r in rows if r.min_edge == trade.min_edge_per_mwh)
    print("Horizon x sizing x gate sweep (validation P&L):")
    print(f"{'horizon':>8}{'size_scale':>12}{'min_edge':>10}{'val P&L £':>12}{'Sharpe':>9}{'trades':>8}")
    for r in rows[:10]:
        print(f"{r.horizon:>8}{r.size_scale:>12.0f}{r.min_edge:>10.0f}{r.total_pnl:>12,.0f}"
              f"{r.sharpe:>9.2f}{r.n_trades:>8}")
    print(f"-> configured gate £{trade.min_edge_per_mwh:.0f}/MWh: horizon={best.horizon}, "
          f"size_scale={best.size_scale} (val P&L £{best.total_pnl:,.0f})")
    print(f"-> validation-tuned gate: £{best_gate.min_edge:.0f}/MWh, horizon={best_gate.horizon}, "
          f"size_scale={best_gate.size_scale} (val P&L £{best_gate.total_pnl:,.0f})\n")

    # Issue #15 — calibrated confidence sizing, tuned strictly inside train+validation:
    # base classifiers on TRAIN, calibration map on the first half of VALIDATION, the
    # probability->size ramp on the second half. Test is not touched.
    X = feats[cols]
    tuned = tune_confidence(df, X, batt, trade, train_idx, val_idx, best.horizon,
                            best.size_scale)
    print(f"Confidence-sizing sweep (validation 2nd half, {tuned.tune_periods} periods; "
          f"heuristic baseline £{tuned.baseline_pnl:,.0f}):")
    print(f"{'p_min':>8}{'p_full':>8}{'val P&L £':>12}{'Sharpe':>9}{'MaxDD':>8}{'trades':>8}{'MWh':>8}")
    for r in tuned.rows[:8]:
        pm, pf = (f"{r.confidence.p_min:.1f}", f"{r.confidence.p_full:.1f}") \
            if r.confidence else ("-", "-")
        print(f"{pm:>8}{pf:>8}{r.total_pnl:>12,.0f}{r.sharpe:>9.2f}{r.max_drawdown:>8.2%}"
              f"{r.n_trades:>8}{r.throughput_mwh:>8,.0f}")
    print(f"-> validation selects: {tuned.selected or 'NO confidence sizing (heuristic)'}; "
          f"best active ramp: {tuned.best_active}\n")

    # Final fit on train+validation at the chosen horizon; evaluate on test only.
    fit_idx = purge(train_idx.union(val_idx), best.horizon)   # no label reaches into test
    y_change = forward_price_change(df, best.horizon)
    y_move = tradeable_move(df, batt.efficiency_one_way, 0.0, best.horizon)
    fit_valid = fit_idx[y_change.loc[fit_idx].notna()]
    reg, _, _ = train_regressor(X.loc[fit_valid], y_change.loc[fit_valid])
    # Regressor for the validation-tuned gate (same model unless it also picked another horizon).
    if best_gate.horizon == best.horizon:
        reg_gate = reg
    else:
        y_gate = forward_price_change(df, best_gate.horizon)
        fit_gate = purge(train_idx.union(val_idx), best_gate.horizon)
        fit_gate = fit_gate[y_gate.loc[fit_gate].notna()]
        reg_gate, _, _ = train_regressor(X.loc[fit_gate], y_gate.loc[fit_gate])
    clf, _, _ = train_classifier(X.loc[fit_valid], y_move.loc[fit_valid])
    auc = roc_auc_score(y_move.loc[test_idx], clf.predict_proba(X.loc[test_idx])[:, 1])

    # Price-path model for MPC (drop tail rows lacking a full forward path). Train on the
    # TRAIN window only so the decay can be tuned on validation without leakage.
    Y_path = forward_price_path(df, MPC_WINDOW)
    train_path = train_idx[Y_path.loc[train_idx].notna().all(axis=1)]
    path_model = fit_path_regressor(X.loc[train_path], Y_path.loc[train_path])

    # Robust MPC: blend the forecast toward the diurnal climatology (fit on TRAIN only) at
    # far horizons. Tune the decay on the VALIDATION window (cheap — reuses the path fit).
    clim = diurnal_climatology(df.loc[train_path])
    dfv = df.loc[val_idx]
    vssp, vsbp = dfv["SystemSellPrice"], dfv["SystemBuyPrice"]
    best_decay, best_decay_pnl = 1.0, -1e18
    for d in (1.0, 0.9, 0.8, 0.6, 0.4, 0.2):
        req = mpc_requests(path_model, X.loc[val_idx], dfv, batt, trade,
                           MPC_WINDOW, MPC_REPLAN, horizon_decay=d, climatology=clim)
        pnl = evaluate(simulate(req, vssp, vsbp, batt, trade), batt).total_pnl
        if pnl > best_decay_pnl:
            best_decay, best_decay_pnl = d, pnl
    print(f"Robust-MPC horizon_decay chosen on validation: {best_decay}\n")

    df_test = df.loc[test_idx]
    ssp, sbp = df_test["SystemSellPrice"], df_test["SystemBuyPrice"]
    p_cal = tuned.model.predict(X.loc[test_idx])
    p_raw = tuned.model.predict(X.loc[test_idx], calibrated=False)
    conf = tuned.best_active
    tag = "val-selected" if tuned.selected == conf else "NOT val-selected"
    strategies = {
        "ML forecast (myopic heuristic)": model_requests(reg, X.loc[test_idx], df_test, batt, trade,
                                              size_scale=best.size_scale),
        f"ML, validation-tuned gate £{best_gate.min_edge:.0f} (h={best_gate.horizon})": model_requests(
            reg_gate, X.loc[test_idx], df_test, batt, with_min_edge(trade, best_gate.min_edge),
            size_scale=best_gate.size_scale),
        f"ML + calibrated conf. sizing ({tag})": model_requests(
            reg, X.loc[test_idx], df_test, batt, trade, size_scale=best.size_scale,
            prob_charge=p_cal[0], prob_discharge=p_cal[1], confidence=conf),
        "ML + RAW-prob sizing (ablation)": model_requests(
            reg, X.loc[test_idx], df_test, batt, trade, size_scale=best.size_scale,
            prob_charge=p_raw[0], prob_discharge=p_raw[1], confidence=conf),
        "MPC (plain, decay=1.0)": mpc_requests(path_model, X.loc[test_idx], df_test,
                                              batt, trade, MPC_WINDOW, MPC_REPLAN),
        f"MPC (robust, decay={best_decay})": mpc_requests(path_model, X.loc[test_idx], df_test,
                                              batt, trade, MPC_WINDOW, MPC_REPLAN,
                                              horizon_decay=best_decay, climatology=clim),
        "LP optimum (true upper bound)": optimal_dispatch(df_test, batt, trade),
        "Perfect-foresight myopic rule": benchmarks.perfect_foresight_myopic(
            df_test, batt, trade, best.horizon),
        "Naive time-of-day": benchmarks.naive_time_of_day(df_test, batt),
    }

    print(f"Test periods: {len(test_idx)}   P(tradeable move) AUC: {auc:.3f}\n")
    print(f"{'strategy':<46}{'P&L £':>12}{'£/MWh':>10}{'Sharpe':>9}{'MaxDD':>8}{'VaR95':>10}{'MWh':>8}")
    for name, req in strategies.items():
        m = evaluate(simulate(req, ssp, sbp, batt, trade), batt)
        print(f"{name:<46}{m.total_pnl:>12,.0f}{m.gross_value_per_mwh:>10.2f}"
              f"{m.sharpe_annualised:>9.2f}{m.max_drawdown:>8.2%}{m.var_95_per_period:>10,.0f}"
              f"{m.throughput_mwh:>8,.0f}")

    reports, _ = evaluate_calibration(tuned.model, df, X, batt, trade, test_idx, best.horizon)
    print_reports(reports, "\nCalibration of P(trade pays net of costs) on the test window "
                           "(clf fit on train, map fit on validation):")

    print("\nTop forecast drivers (Stage 2 attribution):")
    print(feature_importances(reg, cols).head(8).to_string())


if __name__ == "__main__":
    run()
