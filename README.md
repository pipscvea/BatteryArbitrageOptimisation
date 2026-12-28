# Battery Energy Storage Trading & Arbitrage Strategy

A quantitative trading strategy for short-term UK electricity markets: forecast
short-term price/imbalance opportunities, convert probabilistic forecasts into battery
charge/discharge decisions under realistic operating constraints, and evaluate the
**risk-adjusted commercial outcome** — P&L, £/MWh, Sharpe, drawdown, VaR — against
benchmarks.

The guiding question is *not* "how accurate is the price forecast?" but:
**does the forecast produce a commercially useful signal after constraints, costs and
risk?**

📊 **[RESULTS.md](RESULTS.md)** — headline results, findings and figures (start here).
🗺️ **[ROADMAP.md](ROADMAP.md)** — the five-stage plan and what is / isn't built.

## Pipeline

```
market data → features → forecast → decision → simulate (constraints/costs) → risk-adjusted P&L → benchmarks
```

| Stage | Module | Responsibility |
|------|--------|----------------|
| 0 | `config.py`, `data_pipeline.py` | typed config; load & merge price + demand CSVs |
| 2 | `features.py` | past-only feature engineering (+ driver hook) |
| 1 | `labels.py`, `forecasting.py` | forward-looking targets; time-series-CV models |
| 3 | `decision.py`, `strategy.py`, `simulate.py` | forecast → trade → constrained dispatch |
| 4/5 | `evaluate.py`, `benchmarks.py` | Sharpe/drawdown/VaR; strategy comparison |
| — | `backtest.py` | orchestrates a leakage-free, **test-window-only** backtest |

### Leakage control (the key correctness property)
Every feature uses only information available at or before time *t*; the only
forward-looking quantity is the **label**. The backtest splits **chronologically** and
evaluates strictly on the later, unseen window — unlike the original code, which
predicted over the whole dataset. This is verified in `tests/test_pipeline.py`
(`test_features_have_no_lookahead`).

## Data & forecast

**Data** — all from the free, keyless [Elexon BMRS Insights API](https://bmrs.elexon.co.uk/)
(`fetch_bmrs.py`); headline runs use **2 years, 2023–2024, half-hourly** (~35,000 settlement
periods):

| Signal | BMRS dataset | What it is |
|---|---|---|
| System Sell / Buy Price | DISEBSP | GB electricity **imbalance (cash-out) prices**, £/MWh — the traded price |
| Demand | ITSDO (`demand/outturn`) | Transmission system demand, MW |
| Wind | FUELINST (`generation/outturn/summary`) | Wind generation, MW |
| Interconnector flow | FUELINST | Net flow across all interconnectors (INTFR, INTNED, …), MW |
| Gas | FUELINST | CCGT generation, MW |

From these, `features.py` builds **backward-only** features: price lags / rolling
mean & std / spread / volatility, demand lags & rolling stats, calendar (hour, day-of-week,
month, weekend), and wind level/lag/moving-average/**ramp** + interconnector + gas.

**What the model forecasts** — the label is the *only* forward-looking quantity (which is
what keeps the backtest leak-free). Three targets, all predicted from past-only features:

1. **Forward price change** — `SystemSellPrice(t+h) − SystemSellPrice(t)` over a tuned
   horizon (default **h = 4**, ~2 h ahead). A random forest predicts this; the decision
   layer turns it into an expected arbitrage **edge**. *This is the target that drives trading.*
2. **P(tradeable move)** — a classifier estimating "does the next period offer a spread
   large enough to justify a trade?" (`predict_proba`, ≈0.78 AUC out-of-sample).
3. **Forward price *path*** — a multi-output regressor over the next 48 periods, used only
   to feed the LP/MPC dispatch.

The model forecasts **short-term price/imbalance opportunities — not the battery actions**.
A separate decision/optimisation layer converts the forecast into charge/discharge subject
to the operating constraints. Success is measured as **commercial value after costs and
risk**, not forecast accuracy (see the anti-goal in [ROADMAP.md](ROADMAP.md)).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Market data (not committed)
Fetch it directly from the **Elexon BMRS Insights API** (free, keyless):

```bash
python fetch_bmrs.py --from 2024-01-01 --to 2024-03-31
```

This writes the CSVs to the expected layout:

```
SystemSellAndBuyPrices/SystemSellAndBuyPrices-<range>.csv  # StartTime, SystemSellPrice, SystemBuyPrice (£/MWh, DISEBSP)
RollingSystemDemand/RollingSystemDemand-<range>.csv        # StartTime, Demand (MW, ITSDO from demand/outturn)
Drivers/Drivers-<range>.csv                                # StartTime, Wind, InterconnectorNet, Gas (MW, FUELINST @30min)
```

Stage 2 driver features (wind + lags/ramp, net interconnector flow, gas/CCGT) are merged
and engineered automatically when the `Drivers/` CSVs are present, and silently skipped
otherwise. Wind is the dominant short-term price driver (negatively correlated with price).

Note: UK imbalance prices go **negative and zero**, so features avoid log returns
(volatility is the trailing std of price changes).

## Run

```bash
python training.py     # train + persist forecast models on the training window
python backtest.py     # single-window tuned out-of-sample backtest + benchmark comparison
python robustness.py   # expanding-window walk-forward across every quarter (+ plot in figs/)
python risk.py         # Stage 5 risk report: tail metrics, forecast-error sensitivity, regime stress
python calibration.py  # reliability curve + Brier/ECE of P(trade pays), raw vs calibrated (+ plot in figs/)
python docs/build_report.py  # render the "How it works" PDF from figs/ into docs/
python dashboard.py    # build the self-contained performance dashboard -> outputs/dashboard.html
pytest -q              # verify the pipeline on synthetic data (no CSVs needed)
```

`robustness.py` is the credibility run: it walks forward quarter by quarter (train on all
prior data, test on the quarter) and reports per-quarter and aggregate P&L / Sharpe /
drawdown / capture-vs-benchmark, saving a plot to `figs/robustness_walkforward.png`.

`backtest.py` prints a strategy comparison table — ML vs the **LP optimum** (perfect-
foresight optimal dispatch, `optimize.py`, a genuine upper bound), the perfect-foresight
*myopic* reference, and the naïve baseline — with P&L, £/MWh, Sharpe, max drawdown and
VaR, plus the top forecast drivers. Capture-vs-LP is the honest "how much of the
achievable value did the forecast get?" metric.

`calibration.py` calibrates the two *P(trade pays net of costs)* classifiers (base model
fit on train, isotonic/sigmoid map fit on validation only) and reports Brier / ECE /
reliability on the unseen test window. `backtest.py` and `robustness.py` then compare the
heuristic against **calibrated confidence sizing** (`decision.ConfidenceSizing`, tuned on
validation by `tuning.tune_confidence`). Result on 2023–24: calibration improves the
probabilities, but confidence sizing does not beat the heuristic — see
[RESULTS.md](RESULTS.md) §5. It is therefore off by default (`confidence=None`).

## Performance dashboard

`dashboard.py` builds **one self-contained HTML file** (`outputs/dashboard.html`: inline
data, inline SVG charts, no network dependencies) from real pipeline runs — it calls
`robustness.walk_forward`, `risk.compute` and the calibration code directly, so no figure
on the page is hand-entered.

```bash
python dashboard.py                      # historical panels from the market CSVs
python dashboard.py --live               # + live view from the latest BMRS periods
python dashboard.py --live --every 30    # scheduled mode: regenerate every 30 minutes
python dashboard.py --live --skip-history  # live view only (no CSVs needed)
```

Panels: **historical market data** (price, demand, wind / gas / interconnector, with a
date-range filter) · **historical performance** (cumulative P&L, per-quarter bars vs the
LP optimum, myopic reference and naive baseline) · **profit capture** vs the LP optimum
(per quarter, aggregate, distance-to-ceiling) · **forecasting metrics** (forecast vs
realised, reliability / Brier / AUC of the calibrated *P(trade pays)*, and a **near-term
expected £** over the next 1–24 h with a 10–90% band) · **risk** (P&L distribution with
VaR / CVaR, drawdown, forecast-error sensitivity, regime attribution). Every chart has a
hover read-out and a data-table view, and the page follows the light / dark system theme.

The file is still a single self-contained document, but it is laid out as **separate
pages** — Live, Overview, Market data, Performance, Profit capture, Forecasting, Risk —
one shown at a time, switched from the tab bar or the previous / next links. Each page has
its own address (`dashboard.html#market`, `#risk`, …), so a specific page can be
bookmarked or linked.

The near-term expectation is empirical, not modelled: for the latest state (forecast
quantile bin × 6-hour block of the day) it reports the mean and spread of the P&L the
strategy *actually* earned over the following N hours in every earlier out-of-sample
period that was in the same state.

**Live mode** fetches the last 120 days from BMRS (cached under `LiveData/`, only the most
recent days are re-fetched), fits the forecast on everything before the last 30 days,
replays the deployed heuristic over those 30 days out-of-sample, and shows the last 72
hours hour by hour: running P&L vs the hindsight LP optimum and the naive rule, the
current decision, state of charge, realised vs expected edge, and rolling 24-hour capture.
`--every N` keeps regenerating the file (the page reloads itself on the same interval);
or schedule single runs yourself, e.g. cron:

```
*/30 * * * *  cd /path/to/repo && .venv/bin/python dashboard.py --live >> outputs/dashboard.log 2>&1
```

Caveat, also printed on the page: live mode uses BMRS **outturn** data. Prices and demand
for a settlement period are published only after it ends, so "now" is the last period
with complete data and not every input was available at the decision instant — it is a
near-real-time replay, not an execution record.

The historical block is slow (it runs the full walk-forward) and is cached in
`outputs/history_cache.json`, keyed on the data, config and pipeline code; `--rebuild`
forces a recompute. `outputs/` and `LiveData/` are gitignored — commit the builder, never
the output.

## Configuration
- `BatteryConfig.yaml` — capacity/power/efficiency/SoC limits/degradation (consistent kWh & kW).
- `TradingConfig.yaml` — starting balance, transaction cost, and `min_edge_per_mwh`
  (the commercial gate: forecasts below this expected edge are not traded). `backtest.py`
  and `robustness.py` also report a **validation-tuned** gate next to the configured one;
  on 2023–24 it prefers £0–£2 and is worth about +1% (see [RESULTS.md](RESULTS.md) §6).

## Status & honesty note
The pipeline has been run on real GB data (Elexon BMRS, 2023–2024, ~35,000 half-hourly
periods). Headline, out-of-sample over a 7-quarter walk-forward: **£126,165 against an LP
optimum of £224,967 — 56% capture — profitable in 7 of 7 quarters.** The full results,
including the negative ones (MPC, robust MPC and confidence sizing all fail to beat the
simple heuristic), are in [RESULTS.md](RESULTS.md).

Those figures are a backtest, not live trading: no execution latency, settlement
reconciliation or market impact, one battery configuration, one market, two years.

The market CSVs are not committed, so nothing here can be checked from the repo alone —
fetch the data with `fetch_bmrs.py` and re-run `backtest.py`, `robustness.py`, `risk.py`
and `calibration.py` to reproduce every number. Tests use synthetic data only and verify
the plumbing, not the performance.

No trained model is committed: `training.py` fits and saves the forecast models locally
(`*.joblib` is gitignored), and the reports refit from the data on every run.
