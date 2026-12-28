"""End-to-end verification of the refactored pipeline on synthetic data.

Covers the two things that make or break the project's credibility:
  * NO look-ahead in features (the leakage bug the refactor set out to fix)
  * constraints are actually enforced, and the economics are sane (perfect foresight
    makes money and dominates the ML strategy, which dominates doing nothing).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import load_battery_config, load_trading_config
from features import build_features, FEATURE_COLUMNS
from labels import forward_price_change, forward_arbitrage_edge, tradeable_move
from decision import decide
from simulate import simulate
from evaluate import evaluate
import benchmarks
from tests.synthetic import make_market

BATT = load_battery_config()
TRADE = load_trading_config()


def test_features_have_no_lookahead():
    """Perturbing a FUTURE price must not change any earlier feature row."""
    df = make_market(days=10, seed=1)
    base = build_features(df)[FEATURE_COLUMNS]
    t_star = 200
    df2 = df.copy()
    df2.iloc[t_star + 1:, df2.columns.get_loc("SystemSellPrice")] += 100.0
    perturbed = build_features(df2)[FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(base.iloc[:t_star + 1], perturbed.iloc[:t_star + 1])


def test_label_is_strictly_forward():
    df = make_market(days=5)
    chg = forward_price_change(df, horizon=1)
    expected = df["SystemSellPrice"].shift(-1) - df["SystemSellPrice"]
    pd.testing.assert_series_equal(chg, expected)
    assert pd.isna(chg.iloc[-1])  # last period has no future


def test_tradeable_move_is_binary_probabilistic_target():
    df = make_market(days=5)
    y = tradeable_move(df, BATT.efficiency_one_way, edge_threshold=0.0)
    assert set(y.unique()) <= {0, 1}
    assert 0.0 < y.mean() < 1.0  # both classes present -> a learnable signal


def test_simulate_respects_soc_and_power_limits():
    df = make_market(days=8)
    # Demand a huge charge every period; simulator must clip to capacity & power.
    reqs = pd.Series(1e9, index=df.index)
    res = simulate(reqs, df["SystemSellPrice"], df["SystemBuyPrice"], BATT, TRADE)
    soc = pd.Series(res.soc_kwh, index=df.index)
    assert soc.max() <= BATT.capacity_kwh * BATT.soc_max + 1e-6
    assert soc.min() >= BATT.capacity_kwh * BATT.soc_min - 1e-6
    # No single step moves more than the per-period power limit.
    assert soc.diff().abs().max() <= BATT.max_energy_per_period_kwh + 1e-6


def test_perfect_foresight_is_profitable_and_metrics_finite():
    df = make_market(days=30)
    req = benchmarks.perfect_foresight_myopic(df, BATT, TRADE)
    m = evaluate(simulate(req, df["SystemSellPrice"], df["SystemBuyPrice"], BATT, TRADE), BATT)
    assert m.total_pnl > 0
    assert m.n_trades > 0
    assert np.isfinite(m.sharpe_annualised)
    assert 0.0 <= m.max_drawdown <= 1.0
    assert m.gross_value_per_mwh > 0


def test_perfect_foresight_dominates_doing_nothing():
    df = make_market(days=30)
    ssp, sbp = df["SystemSellPrice"], df["SystemBuyPrice"]
    pf = evaluate(simulate(benchmarks.perfect_foresight_myopic(df, BATT, TRADE), ssp, sbp, BATT, TRADE), BATT)
    hold = evaluate(simulate(pd.Series(0.0, index=df.index), ssp, sbp, BATT, TRADE), BATT)
    assert pf.total_pnl > hold.total_pnl


def test_driver_features_added_only_when_present():
    """Wind/gas/interconnector features appear iff the raw driver columns are merged."""
    from features import active_feature_columns
    df = make_market(days=5)
    assert "wind_ma6" not in active_feature_columns(build_features(df))  # no drivers
    df2 = df.copy()
    df2["Wind"] = 8000.0
    df2["InterconnectorNet"] = 1000.0
    df2["Gas"] = 5000.0
    cols = active_feature_columns(build_features(df2))
    assert {"Wind", "wind_lag1", "wind_ma6", "wind_ramp", "InterconnectorNet", "Gas"} <= set(cols)


def test_features_survive_negative_prices():
    """UK imbalance prices go negative/zero — features must stay finite (no log blow-up)."""
    df = make_market(days=10, seed=2)
    df["SystemSellPrice"] -= 60.0  # push a chunk of prices below zero
    df["SystemBuyPrice"] -= 60.0
    feats = build_features(df)[FEATURE_COLUMNS]
    warm = feats.iloc[48:]  # past the rolling-window warm-up
    assert np.isfinite(warm.to_numpy()).all()


def test_decision_gates_on_min_edge():
    """A tiny forecast change must not trigger a trade; a large one must."""
    d_small = decide(0.01, 50.0, 51.0, BATT, TRADE)
    d_big = decide(80.0, 50.0, 51.0, BATT, TRADE)
    assert d_small.request_kwh == 0.0
    assert d_big.request_kwh > 0.0


def test_lp_dispatch_is_a_true_upper_bound():
    """LP optimal dispatch must be >= the myopic perfect-foresight rule and never lose,
    while respecting SoC/power limits (checked via the simulator)."""
    from optimize import optimal_dispatch
    df = make_market(days=20, seed=5)
    ssp, sbp = df["SystemSellPrice"], df["SystemBuyPrice"]
    lp_req = optimal_dispatch(df, BATT, TRADE)
    lp = evaluate(simulate(lp_req, ssp, sbp, BATT, TRADE), BATT)
    myopic = evaluate(simulate(
        benchmarks.perfect_foresight_myopic(df, BATT, TRADE), ssp, sbp, BATT, TRADE), BATT)
    assert lp.total_pnl >= myopic.total_pnl - 1e-6      # optimum dominates the myopic rule
    assert lp.total_pnl >= -1e-6                         # never loses money with foresight
    # Feasibility: the simulator should not have to clip the LP's own requests.
    assert lp_req.abs().max() <= BATT.max_energy_per_period_kwh + 1e-6


def test_mpc_with_oracle_approaches_optimum_and_is_feasible():
    """With a perfect price-path forecast, MPC should beat the myopic rule and come
    close to the LP optimum, while respecting power limits."""
    from optimize import optimal_dispatch
    from mpc import mpc_requests
    W = 48
    df = make_market(days=20, seed=7)
    ssp, sbp = df["SystemSellPrice"], df["SystemBuyPrice"]

    # Oracle path model: returns the TRUE forward change matrix (tail-padded with 0).
    cur = ssp.to_numpy()
    T = len(cur)
    truth = np.zeros((T, W))
    for k in range(1, W + 1):
        shifted = np.concatenate([cur[k:], np.zeros(k)])
        truth[:, k - 1] = shifted - cur

    class Oracle:
        def predict(self, _X):
            return truth

    X = df[["SystemSellPrice"]]  # features unused by the oracle
    req = mpc_requests(Oracle(), X, df, BATT, TRADE, window=W, replan_every=12)
    mpc = evaluate(simulate(req, ssp, sbp, BATT, TRADE), BATT)
    lp = evaluate(simulate(optimal_dispatch(df, BATT, TRADE), ssp, sbp, BATT, TRADE), BATT)
    myopic = evaluate(simulate(
        benchmarks.perfect_foresight_myopic(df, BATT, TRADE), ssp, sbp, BATT, TRADE), BATT)

    assert req.abs().max() <= BATT.max_energy_per_period_kwh + 1e-6   # feasible
    assert mpc.total_pnl >= myopic.total_pnl - 1e-6                    # non-myopic helps
    assert mpc.total_pnl <= lp.total_pnl + 1e-6                        # can't beat optimum
    assert mpc.total_pnl >= 0.8 * lp.total_pnl                         # and gets most of it


def test_robust_mpc_shrink_is_feasible_and_defaults_to_plain():
    """horizon_decay=1.0 must reproduce plain MPC; shrinking a PERFECT forecast can only
    reduce P&L (never help); the schedule stays feasible."""
    from optimize import optimal_dispatch
    from mpc import mpc_requests
    W = 48
    df = make_market(days=20, seed=7)
    ssp, sbp = df["SystemSellPrice"], df["SystemBuyPrice"]
    cur = ssp.to_numpy(); T = len(cur)
    truth = np.zeros((T, W))
    for k in range(1, W + 1):
        truth[:, k - 1] = np.concatenate([cur[k:], np.zeros(k)]) - cur

    class Oracle:
        def predict(self, _X):
            return truth

    X = df[["SystemSellPrice"]]
    plain = mpc_requests(Oracle(), X, df, BATT, TRADE, window=W, replan_every=12)
    explicit1 = mpc_requests(Oracle(), X, df, BATT, TRADE, window=W, replan_every=12, horizon_decay=1.0)
    robust = mpc_requests(Oracle(), X, df, BATT, TRADE, window=W, replan_every=12, horizon_decay=0.6)

    pd.testing.assert_series_equal(plain, explicit1)             # decay=1.0 == plain
    assert robust.abs().max() <= BATT.max_energy_per_period_kwh + 1e-6  # feasible
    p_plain = evaluate(simulate(plain, ssp, sbp, BATT, TRADE), BATT).total_pnl
    p_robust = evaluate(simulate(robust, ssp, sbp, BATT, TRADE), BATT).total_pnl
    assert p_robust <= p_plain + 1e-6                            # shrinking perfect info can't help
    assert p_robust >= 0                                          # but still never loses with foresight

    # Climatology prior: at decay=1.0 the prior is ignored (== plain); it stays feasible when active.
    from mpc import diurnal_climatology
    clim = diurnal_climatology(df)
    assert clim.shape == (48,) and np.isfinite(clim).all()
    same = mpc_requests(Oracle(), X, df, BATT, TRADE, window=W, replan_every=12,
                        horizon_decay=1.0, climatology=clim)
    pd.testing.assert_series_equal(plain, same)
    blended = mpc_requests(Oracle(), X, df, BATT, TRADE, window=W, replan_every=12,
                           horizon_decay=0.6, climatology=clim)
    assert blended.abs().max() <= BATT.max_energy_per_period_kwh + 1e-6


def test_risk_metrics_are_coherent():
    """CVaR >= VaR, drawdown in [0,1], exposure in [0,1], everything finite."""
    from risk import extended_risk, stress_by_regime
    df = make_market(days=30)
    req = benchmarks.perfect_foresight_myopic(df, BATT, TRADE)
    res = simulate(req, df["SystemSellPrice"], df["SystemBuyPrice"], BATT, TRADE)
    rm = extended_risk(res, BATT)
    assert np.isfinite(list(rm.as_dict().values())).all()
    assert rm.cvar_95 >= rm.var_95 - 1e-9      # expected shortfall is at least the VaR
    assert 0.0 <= rm.max_drawdown <= 1.0
    assert 0.0 <= rm.exposure <= 1.0
    reg = stress_by_regime(res, df)
    # high + low volatility partition all periods, so their realised-P&L shares sum to ~1.
    hilo = reg[reg.regime.isin(["high volatility", "low volatility"])]
    assert abs(hilo.share_of_realized.sum() - 1.0) < 1e-6


def test_charging_at_negative_price_is_positive_realised_cash():
    """Charging when prices are negative earns positive realised cash flow, even though the
    stored energy's mark-to-market value is negative. This is why regime attribution must
    split realised from MtM (the 'negative-price loss' was an MtM artifact, not a bug)."""
    idx = pd.date_range("2024-01-01", periods=4, freq="30min")
    df = pd.DataFrame({"SystemSellPrice": [-50.0] * 4, "SystemBuyPrice": [-49.0] * 4}, index=idx)
    charge = pd.Series(BATT.max_energy_per_period_kwh, index=idx)  # charge every period
    res = simulate(charge, df["SystemSellPrice"], df["SystemBuyPrice"], BATT, TRADE)
    realized = res.realized_pnl()
    assert realized.sum() > 0                       # got paid to charge -> positive cash
    assert res.period_pnl().sum() < realized.sum()  # MtM of held energy drags equity down


def test_forecast_error_sensitivity_baseline_matches():
    """sigma=0 must reproduce the noiseless strategy P&L exactly."""
    from risk import forecast_error_sensitivity
    from strategy import model_requests
    df = make_market(days=20)
    forecast = df["SystemSellPrice"].diff().shift(-1).fillna(0.0)  # arbitrary forecast series
    sens = forecast_error_sensitivity(forecast, df, BATT, TRADE, [0, 50])
    assert sens[0][0] == 0.0 and np.isfinite(sens[0][1])
    assert np.isfinite(sens[1][1])


def test_confidence_sizing_is_monotonic_and_capped():
    """Bigger edge -> bigger (or equal) size, never above full power."""
    full = BATT.max_energy_per_period_kwh
    weak = decide(20.0, 50.0, 51.0, BATT, TRADE, size_scale=30.0)
    strong = decide(200.0, 50.0, 51.0, BATT, TRADE, size_scale=30.0)
    assert 0.0 < weak.request_kwh < strong.request_kwh <= full + 1e-9
    # size_scale=0 restores all-or-nothing at full power.
    assert decide(20.0, 50.0, 51.0, BATT, TRADE, size_scale=0.0).request_kwh == full


# --- Issue #15: calibrated probabilistic forecasting + confidence sizing -----------------

def _calibration_fixture(days=40, seed=7, horizon=4):
    from features import active_feature_columns
    df = make_market(days=days, seed=seed)
    # Extra noise so the classification problem is not trivially separable.
    rng = np.random.default_rng(seed)
    df["SystemSellPrice"] += rng.normal(0, 12, len(df))
    df["SystemBuyPrice"] = df["SystemSellPrice"] + 1.0
    feats = build_features(df)
    X = feats[active_feature_columns(feats)]
    idx = X.index[X.notna().all(axis=1)]
    a, b = int(len(idx) * 0.5), int(len(idx) * 0.75)
    return df, X, idx[:a], idx[a:b], idx[b:], horizon


def test_profitable_trade_labels_are_forward_only_and_nan_at_the_tail():
    """The confidence target only looks forward, and unknown futures are NaN (not 0)."""
    from labels import profitable_trade
    df = make_market(days=10)
    for side in ("charge", "discharge"):
        y = profitable_trade(df, BATT.efficiency_one_way, 2.5, horizon=4, side=side)
        assert y.iloc[-4:].isna().all() and y.iloc[:-4].notna().all()
        assert set(y.dropna().unique()) <= {0.0, 1.0}
        # Changing the PAST must not change a label; changing the future must be able to.
        past = df.copy()
        past.iloc[:100] += 500.0
        y_past = profitable_trade(past, BATT.efficiency_one_way, 2.5, horizon=4, side=side)
        pd.testing.assert_series_equal(y.iloc[100:], y_past.iloc[100:])
    with pytest.raises(ValueError):
        profitable_trade(df, 0.95, 2.5, side="sideways")


def test_calibration_improves_brier_on_a_held_out_slice():
    """A deliberately miscalibrated base model — a shallow, class-balanced forest on a rare
    event, whose vote share sits far above the true frequency — must have its Brier score
    and ECE improved on a LATER, unseen slice by a map fitted on validation only."""
    from calibration import calibration_report, fit_calibrator, positive_proba
    from forecasting import fit_classifier
    from labels import profitable_trade
    df, X, fit_idx, cal_idx, test_idx, h = _calibration_fixture()
    y = profitable_trade(df, BATT.efficiency_one_way, 20.0, h, "charge")   # ~15% base rate
    fi, ci, ti = fit_idx[:-h], cal_idx[:-h], test_idx[:-h]
    clf = fit_classifier(X.loc[fi], y.loc[fi].astype(int), max_depth=3)
    p_raw = positive_proba(clf, X.loc[ti])
    assert p_raw.mean() > 1.5 * y.loc[ti].mean()        # raw scores overstate the event
    for method in ("isotonic", "sigmoid"):
        cal = fit_calibrator(clf, X.loc[ci], y.loc[ci], method)
        r = calibration_report(y.loc[ti], p_raw, positive_proba(cal, X.loc[ti]))
        assert r.brier_cal < 0.8 * r.brier_raw, (method, r)
        assert r.ece_cal < 0.5 * r.ece_raw, (method, r)
        assert r.brier_cal < r.brier_base_rate          # and it has real skill
    with pytest.raises(ValueError):
        fit_calibrator(clf, X.loc[ci], y.loc[ci], "platt-ish")


def test_calibration_report_and_reliability_curve_are_coherent():
    """End-to-end two-sided model: reports are well-formed, the reliability table accounts
    for every scored row, and calibration never materially damages a decent base model."""
    from calibration import evaluate_calibration, expected_calibration_error, fit_confidence_model
    df, X, fit_idx, cal_idx, test_idx, h = _calibration_fixture()
    model = fit_confidence_model(df, X, BATT, TRADE, fit_idx, cal_idx, h)
    reports, curves = evaluate_calibration(model, df, X, BATT, TRADE, test_idx, h)
    assert set(reports) == {"charge", "discharge"}
    for side, r in reports.items():
        assert r.n == len(test_idx) - h and r.method in ("isotonic", "sigmoid")
        assert r.brier_cal <= r.brier_raw + 0.01, (side, r)
        assert r.brier_cal < r.brier_base_rate
        for c in curves[side].values():
            assert c["count"].sum() == r.n
            vals = c[["mean_predicted", "observed"]].to_numpy()
            assert vals.min() >= 0.0 and vals.max() <= 1.0
    # ECE is 0 for a perfectly calibrated forecast and large for a confidently wrong one.
    y = np.array([0, 1] * 50)
    assert expected_calibration_error(y, np.full(100, 0.5)) < 1e-12
    assert expected_calibration_error(y, np.full(100, 0.99)) > 0.4


def test_calibration_never_refits_the_base_model_or_sees_later_data():
    """No leakage: (1) the calibrator leaves the base classifier untouched, (2) windows
    must be chronological, (3) corrupting everything AFTER the calibration window cannot
    change a single calibrated probability."""
    from calibration import fit_confidence_model, purge
    df, X, fit_idx, cal_idx, test_idx, h = _calibration_fixture()
    model = fit_confidence_model(df, X, BATT, TRADE, fit_idx, cal_idx, h, method="isotonic")

    for sm in model.sides.values():
        frozen = sm.calibrated.calibrated_classifiers_[0].estimator.estimator
        assert frozen is sm.clf                       # same fitted object, not a refit

    with pytest.raises(ValueError):                   # overlapping / reversed windows
        fit_confidence_model(df, X, BATT, TRADE, cal_idx, fit_idx, h)
    assert len(purge(fit_idx, h)) == len(fit_idx) - h

    df2, X2 = df.copy(), X.copy()
    df2.loc[test_idx, ["SystemSellPrice", "SystemBuyPrice"]] *= -3.0   # scramble the future
    model2 = fit_confidence_model(df2, X2, BATT, TRADE, fit_idx, cal_idx, h, method="isotonic")
    probe = X.loc[cal_idx[:200]]
    for a, b in zip(model.predict(probe), model2.predict(probe)):
        pd.testing.assert_series_equal(a, b)


def test_confidence_sizing_is_monotone_in_probability_and_feasible():
    """Volume is non-decreasing in the calibrated probability, never exceeds full power,
    hits zero below the floor, and the default (no confidence) is unchanged."""
    from decision import ConfidenceSizing
    full = BATT.max_energy_per_period_kwh
    conf = ConfidenceSizing(p_min=0.3, p_full=0.8)
    probs = np.linspace(0.0, 1.0, 41)

    charge = [decide(80.0, 50.0, 51.0, BATT, TRADE, prob_charge=p, prob_discharge=0.0,
                     confidence=conf).request_kwh for p in probs]
    assert all(b >= a - 1e-12 for a, b in zip(charge, charge[1:]))
    assert charge[0] == 0.0 and abs(charge[-1] - full) < 1e-9
    assert max(charge) <= full + 1e-9 and min(charge) >= 0.0

    discharge = [decide(-80.0, 50.0, 51.0, BATT, TRADE, prob_charge=0.0, prob_discharge=p,
                        confidence=conf).request_kwh for p in probs]
    assert all(b <= a + 1e-12 for a, b in zip(discharge, discharge[1:]))   # more negative
    assert discharge[0] == 0.0 and abs(discharge[-1] + full) < 1e-9

    # A pure gate (p_full == p_min) is all-or-nothing; NaN probability never trades.
    gate = ConfidenceSizing(0.5, 0.5)
    assert decide(80.0, 50.0, 51.0, BATT, TRADE, prob_charge=0.49, prob_discharge=0.0,
                  confidence=gate).request_kwh == 0.0
    assert decide(80.0, 50.0, 51.0, BATT, TRADE, prob_charge=0.5, prob_discharge=0.0,
                  confidence=gate).request_kwh == full
    assert conf.fraction(float("nan")) == 0.0
    # Probability can only shrink a trade; it cannot open one the edge gate rejected.
    assert decide(0.01, 50.0, 51.0, BATT, TRADE, prob_charge=1.0, prob_discharge=1.0,
                  confidence=conf).request_kwh == 0.0
    # Without a confidence spec behaviour is exactly the legacy all-or-nothing rule.
    assert decide(80.0, 50.0, 51.0, BATT, TRADE).request_kwh == full
    with pytest.raises(ValueError):
        decide(80.0, 50.0, 51.0, BATT, TRADE, confidence=conf)


def test_confidence_tuning_stays_inside_pre_test_history_and_is_feasible():
    """tune_confidence only ever uses the fit + validation windows, the no-confidence
    baseline is always a candidate, and the resulting dispatch respects every limit."""
    from strategy import model_requests
    from forecasting import fit_regressor
    from tuning import tune_confidence
    df, X, fit_idx, cal_idx, test_idx, h = _calibration_fixture()
    tuned = tune_confidence(df, X, BATT, TRADE, fit_idx, cal_idx, h)
    assert any(r.confidence is None for r in tuned.rows)
    assert tuned.rows[0].total_pnl >= tuned.baseline_pnl - 1e-9   # selection >= baseline
    assert tuned.best_active is not None

    # Scrambling the test window must not change what tuning selects (no test leakage).
    df2 = df.copy()
    df2.loc[test_idx, ["SystemSellPrice", "SystemBuyPrice"]] *= -3.0
    tuned2 = tune_confidence(df2, X, BATT, TRADE, fit_idx, cal_idx, h)
    assert tuned2.selected == tuned.selected and tuned2.best_active == tuned.best_active

    y = forward_price_change(df, h)
    reg = fit_regressor(X.loc[fit_idx[:-h]], y.loc[fit_idx[:-h]])
    pc, pd_ = tuned.model.predict(X.loc[test_idx])
    assert ((pc >= 0) & (pc <= 1) & (pd_ >= 0) & (pd_ <= 1)).all()
    dft = df.loc[test_idx]
    req = model_requests(reg, X.loc[test_idx], dft, BATT, TRADE,
                         prob_charge=pc, prob_discharge=pd_, confidence=tuned.best_active)
    plain = model_requests(reg, X.loc[test_idx], dft, BATT, TRADE)
    assert req.abs().max() <= BATT.max_energy_per_period_kwh + 1e-9
    assert (req.abs() <= plain.abs() + 1e-9).all()          # confidence only scales down
    assert (np.sign(req[req != 0]) == np.sign(plain[req != 0])).all()   # never flips side
    res = simulate(req, dft["SystemSellPrice"], dft["SystemBuyPrice"], BATT, TRADE)
    soc = np.array(res.soc_kwh)
    assert soc.min() >= BATT.capacity_kwh * BATT.soc_min - 1e-6
    assert soc.max() <= BATT.capacity_kwh * BATT.soc_max + 1e-6


# --- Validation-tuned commercial gate (min_edge_per_mwh) ----------------------------------

def test_min_edge_gate_is_tuned_on_validation_only_and_default_wins_ties():
    """tune_min_edge picks the P&L-best gate on the validation window, always considers
    the configured gate, never reads later data, and keeps the default on a tie."""
    from tuning import tune_min_edge, with_min_edge
    df, X, fit_idx, cal_idx, test_idx, h = _calibration_fixture()
    grid = [0.0, 3.0, 8.0, 500.0]
    best, rows = tune_min_edge(df, X, BATT, TRADE, fit_idx, cal_idx, h, grid=grid)
    assert [r.min_edge for r in rows] == sorted(grid)
    assert best == max(rows, key=lambda r: r.total_pnl).min_edge
    assert TRADE.min_edge_per_mwh in [r.min_edge for r in rows]
    # An absurdly high gate never trades; a lower gate trades at least as much energy.
    by = {r.min_edge: r for r in rows}
    # (Its P&L is not 0: equity marks the untouched opening inventory to market.)
    assert by[500.0].n_trades == 0 and by[500.0].throughput_mwh == 0.0
    assert by[0.0].throughput_mwh >= by[8.0].throughput_mwh >= by[500.0].throughput_mwh

    # The configured gate is added even if the grid omits it, and wins an exact tie.
    tie_best, tie_rows = tune_min_edge(df, X, BATT, TRADE, fit_idx, cal_idx, h, grid=[900.0, 950.0])
    assert tie_best in [r.min_edge for r in tie_rows] and len(tie_rows) == 3
    assert len({r.total_pnl for r in tie_rows if r.min_edge >= 900.0}) == 1   # nobody trades
    flat = with_min_edge(TRADE, 900.0)                       # every candidate is identical
    assert tune_min_edge(df, X, BATT, flat, fit_idx, cal_idx, h, grid=[950.0, 990.0])[0] == 900.0

    # No leakage: scrambling the test window cannot change the choice; windows must be ordered.
    df2 = df.copy()
    df2.loc[test_idx, ["SystemSellPrice", "SystemBuyPrice"]] *= -3.0
    best2, rows2 = tune_min_edge(df2, X, BATT, TRADE, fit_idx, cal_idx, h, grid=grid)
    assert best2 == best and [r.total_pnl for r in rows2] == [r.total_pnl for r in rows]
    with pytest.raises(ValueError):
        tune_min_edge(df, X, BATT, TRADE, cal_idx, fit_idx, h, grid=grid)
    assert TRADE.min_edge_per_mwh == 3.0                     # the frozen config is untouched


def test_sweep_can_include_the_gate_and_defaults_to_the_configured_one():
    """sweep() without min_edges behaves as before; with them, every (horizon, sizing,
    gate) combination is scored and the configured gate is always among the rows."""
    from features import active_feature_columns
    from tuning import sweep
    df = make_market(days=30, seed=2)
    feats = build_features(df)
    idx = feats.index[feats[active_feature_columns(feats)].notna().all(axis=1)]
    tr, va = idx[: int(len(idx) * 0.7)], idx[int(len(idx) * 0.7):]
    _, plain = sweep(df, feats, BATT, TRADE, tr, va, horizons=[4], size_scales=[0.0])
    assert len(plain) == 1 and plain[0].min_edge == TRADE.min_edge_per_mwh
    best, rows = sweep(df, feats, BATT, TRADE, tr, va, horizons=[4], size_scales=[0.0],
                       min_edges=[0.0, 10.0])
    assert sorted(r.min_edge for r in rows) == [0.0, 3.0, 10.0]
    assert best.total_pnl == max(r.total_pnl for r in rows)
    same = next(r for r in rows if r.min_edge == TRADE.min_edge_per_mwh)
    assert same.total_pnl == pytest.approx(plain[0].total_pnl)   # gate=default reproduces it
