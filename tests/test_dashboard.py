"""Dashboard builder verified on synthetic data only (no CSVs, no network).

The dashboard's promise is that every number traces to a real pipeline run, so these
tests check the plumbing between the pipeline and the page: totals agree with the
walk-forward, the expectation is empirical and uses only earlier periods, the live replay
is out-of-sample and feasible, and the HTML is genuinely self-contained.
"""
import json
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dashboard
from config import load_battery_config, load_trading_config
from data_pipeline import assemble_frames
from tests.synthetic import make_market

BATT = load_battery_config()
TRADE = load_trading_config()


@pytest.fixture(scope="module")
def history():
    # 130 days from 2017-01-01: Q1 is the warm-up history, Q2 (partial) is traded unseen.
    return dashboard.clean(dashboard.build_history(make_market(days=130, seed=3), BATT, TRADE))


@pytest.fixture(scope="module")
def live():
    return dashboard.build_live(make_market(days=60, seed=4), BATT, TRADE,
                                replay_days=20, window_hours=72)


def test_history_is_strict_json_and_totals_trace_to_the_walk_forward(history):
    json.dumps(history, allow_nan=False)                     # no NaN/inf, no numpy types
    q, tot, eq = history["quarters"], history["totals"], history["equity"]
    assert len(q) == tot["n_quarters"] >= 1
    for key in ("ml", "conf", "lp", "myopic", "naive"):
        assert tot[key] == pytest.approx(sum(r[f"{key}_pnl"] for r in q))
        # The plotted curve is the same P&L, minus each quarter's opening revaluation.
        assert eq[key][-1] == pytest.approx(tot[key], abs=max(50.0, 0.02 * abs(tot[key])))
    assert tot["capture"] == pytest.approx(tot["ml"] / tot["lp"])
    assert tot["lp"] >= tot["ml"] - 1e-6                     # nothing beats the LP optimum
    assert all(r["lp_pnl"] >= r["ml_pnl"] - 1e-6 for r in q)
    assert len(eq["t"]) == len(eq["ml"]) and eq["t"] == sorted(eq["t"])


def test_market_block_is_hourly_and_matches_the_source():
    df = make_market(days=5)
    m = dashboard.market_block(df)
    assert m["step_ms"] == 3_600_000 and len(m["ssp"]) == 5 * 24
    assert m["ssp"][0] == pytest.approx(df["SystemSellPrice"].iloc[:2].mean(), abs=0.01)
    assert m["wind"] is None                                 # drivers absent -> not invented
    assert 0.0 <= m["single_price_share"] <= 1.0


def test_forecast_and_risk_blocks_are_coherent(history):
    f, r = history["forecast"], history["risk"]
    assert f["n"] > 0 and f["rmse"] >= f["mae"] >= 0
    assert sum(b["n"] for b in f["binned"]) == f["n"]
    assert [b["forecast"] for b in f["binned"]] == sorted(b["forecast"] for b in f["binned"])
    for side in ("charge", "discharge"):
        s = f["sides"][side]
        for curve in (s["curve_raw"], s["curve_cal"]):
            assert sum(c["n"] for c in curve) == s["n"]
            assert all(0.0 <= c["p"] <= 1.0 and 0.0 <= c["obs"] <= 1.0 for c in curve)
        assert 0.0 <= s["brier_cal"] <= 1.0
    assert sum(r["hist"]["counts"]) == r["periods"]          # clipped tails are still counted
    assert len(r["hist"]["edges"]) == len(r["hist"]["counts"]) + 1
    assert r["metrics"]["cvar_95"] >= r["metrics"]["var_95"] - 1e-9
    assert min(r["drawdown"]["dd"]) >= 0
    assert r["sensitivity"][0]["sigma"] == 0
    assert {g["regime"] for g in r["regimes"]} >= {"all periods", "negative price"}


def test_expectation_is_empirical_and_uses_only_earlier_periods():
    idx = pd.date_range("2024-01-01", periods=48 * 40, freq="30min")
    rng = np.random.default_rng(0)
    forecast = pd.Series(rng.normal(0, 10, len(idx)), index=idx)

    # A strategy earning exactly £1 every period must be expected to earn 2*h over h hours.
    e = dashboard.expectation_block(pd.Series(1.0, index=idx), forecast, BATT)
    for h in e["horizons"]:
        assert h["mean"] == pytest.approx(2 * h["hours"])
        assert h["p10"] == pytest.approx(h["p90"])
    assert e["state"]["as_of"] == dashboard.to_ms(idx[-1:])[0]

    # Real dispersion -> an ordered band. Outcomes are strictly FORWARD windows (t+1..t+n):
    # a period's own P&L is never part of its own outcome, so the very first period's P&L
    # can influence nothing.
    pnl = pd.Series(rng.normal(1, 5, len(idx)), index=idx)
    e1 = dashboard.expectation_block(pnl, forecast, BATT)
    assert all(h["p10"] <= h["p50"] <= h["p90"] for h in e1["horizons"])
    assert all(h["n"] >= 20 for h in e1["horizons"])
    bumped = pnl.copy()
    bumped.iloc[0] += 1e6   
    for got, want in zip(dashboard.expectation_block(bumped, forecast, BATT)["horizons"],
                         e1["horizons"]):
        assert got == pytest.approx(want, abs=1e-6)       # (cumsum round-off only)
    # Too little history -> no expectation rather than a made-up one.
    assert dashboard.expectation_block(pnl.iloc[:100], forecast.iloc[:100], BATT) is None


def test_live_replay_is_out_of_sample_feasible_and_internally_consistent(live):
    assert live["train_to"] < live["replay_from"] <= live["hours"][0]["t"]
    hours = live["hours"]
    assert len(hours) == live["window_hours"] == 72
    assert [h["t"] for h in hours] == sorted(h["t"] for h in hours)
    assert hours[-1]["t"] <= live["as_of"]
    for k in ("ml", "lp", "naive"):
        assert hours[-1][f"cum_{k}"] == pytest.approx(sum(h[f"pnl_{k}"] for h in hours))
        assert live["totals"][k] == pytest.approx(hours[-1][f"cum_{k}"])
    assert all(BATT.soc_min - 1e-9 <= h["soc_frac"] <= BATT.soc_max + 1e-9 for h in hours)
    assert {h["decision"] for h in hours} <= {"charge", "discharge", "hold"}
    assert live["totals"]["replay_lp"] >= live["totals"]["replay_ml"] - 1e-6   # LP is the ceiling
    last = live["latest"]
    assert last["decision"] in ("charge", "discharge", "hold")
    assert abs(last["executed_kwh"]) <= abs(last["request_kwh"]) + 1e-9
    assert last["soc_frac"] == pytest.approx(hours[-1]["soc_frac"])
    json.dumps(dashboard.clean(live), allow_nan=False)


def test_live_replay_needs_enough_data():
    with pytest.raises(ValueError):
        dashboard.build_live(make_market(days=5), BATT, TRADE)


def test_render_is_self_contained_and_escapes_data(history, live):
    data = dashboard.assemble(history, live, BATT, TRADE, refresh_minutes=30)
    data["meta"]["probe"] = "</script><script>alert(1)</script>"
    html = dashboard.render(data)
    # No network dependencies: nothing is loaded from a URL (the SVG namespace is a string).
    assert not re.search(r"""(src|href)\s*=\s*["']https?:""", html)
    assert "@import" not in html and "<link" not in html
    assert html.count("</script>") == 2                      # data block + code block only
    # Separate pages live inside the one file, routed on the URL hash.
    assert 'addEventListener("hashchange"' in html
    for page in ("live", "overview", "market", "performance", "capture", "forecast", "risk"):
        assert f'section("{page}"' in html
    assert '<meta http-equiv="refresh" content="1800">' in html
    payload = html.split('<script type="application/json" id="data">')[1].split("</script>")[0]
    assert json.loads(payload)["meta"]["probe"] == data["meta"]["probe"]
    # Historical-only build: no auto-refresh, and the page still renders its data.
    static = dashboard.render(dashboard.assemble(history, None, BATT, TRADE, refresh_minutes=30))
    assert "http-equiv" not in static


def test_live_cache_merge_prefers_fresh_rows_and_trims_the_window(tmp_path):
    path = tmp_path / "prices.csv"
    old = [{"StartTime": "2026-01-01T00:00:00Z", "SystemSellPrice": 1.0},
           {"StartTime": "2026-01-05T00:00:00Z", "SystemSellPrice": 5.0}]
    dashboard._merge_cache(path, old, date(2026, 1, 1))
    new = [{"StartTime": "2026-01-05T00:00:00Z", "SystemSellPrice": 55.0},
           {"StartTime": "2026-01-06T00:00:00Z", "SystemSellPrice": 6.0}]
    out = dashboard._merge_cache(path, new, date(2026, 1, 3))
    assert out["StartTime"].tolist() == ["2026-01-05T00:00:00Z", "2026-01-06T00:00:00Z"]
    assert out["SystemSellPrice"].tolist() == [55.0, 6.0]          # revised value wins
    assert pd.read_csv(path)["StartTime"].tolist() == out["StartTime"].tolist()


def test_assemble_frames_matches_the_csv_pipeline_semantics():
    df = make_market(days=3).reset_index()
    df["StartTime"] = df["StartTime"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    prices = df[["StartTime", "SystemSellPrice", "SystemBuyPrice"]].copy()
    prices.loc[10, "SystemSellPrice"] = 0.0                     # zero => interpolated
    demand = df[["StartTime", "Demand"]].iloc[:-4]              # inner join trims the tail
    out = assemble_frames(prices, demand)
    assert len(out) == len(df) - 4 and out.index.is_monotonic_increasing
    assert out["SystemSellPrice"].iloc[10] == pytest.approx(
        (df["SystemSellPrice"].iloc[9] + df["SystemSellPrice"].iloc[11]) / 2)
    assert list(out.columns) == ["SystemSellPrice", "SystemBuyPrice", "Demand"]
