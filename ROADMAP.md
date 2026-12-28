# Roadmap — Battery Energy Storage Trading & Arbitrage Strategy

**Objective (the thing we optimise the whole project around):**
> Does the forecast generate a *commercially useful trading signal* after constraints,
> costs and risk are considered? — not "how statistically accurate is the price forecast".

End-to-end target pipeline:

```
Market data → fundamental analysis → probabilistic forecast → opportunity detection
   → trading decision → optimisation → P&L → risk analysis → explanation of performance
```

## Five stages

### 1. Market forecasting
Forecast something *commercially meaningful*, not just "next price":
- intraday price, day-ahead → intraday spread, imbalance price
- short-term price direction, volatility
- **probability of a sufficiently large price move** (the trading-oriented target):
  "Given information at 12:00, P(next period offers a spread large enough to justify a trade)?"

Status: `labels.py` defines forward-looking targets incl. a probabilistic
`tradeable_move` classifier target. Regression + directional targets implemented.
The forecast **horizon is tuned on a validation window** (`tuning.py`) — a battery
arbitrages the daily swing, so h=1 is the wrong lever; the sweep selects it by
commercial P&L. The **edge gate `min_edge_per_mwh` is tuned the same way**
(`tuning.tune_min_edge`): validation always prefers £0–£2 over the configured £3, worth
+1.3% out-of-sample (£127.8k vs £126.2k; better in 6/7 quarters) — real but small, and the
response is flat below £3, so the config default is left as is. **Probabilistic calibration is done** (`calibration.py`, issue #15):
P(charge pays) / P(discharge pays) classifiers are calibrated on validation only
(isotonic/sigmoid on a frozen base model) and reported with reliability curves, Brier and
ECE. Out-of-sample Brier improves in 6/7 walk-forward quarters (0.199 → 0.196) — a real
but small gain, because the raw forest was already close to calibrated.

### 2. Identify market drivers
Make it Market Analysis & Trading, not generic ML. Candidate drivers:
demand, wind/solar generation, interconnector flows, system imbalance, gas price,
carbon, temperature/weather, outages, historical price behaviour.
Then ask: *why* did the model predict this move? (feature attribution).

Status: `features.py` builds price/demand/time features plus, when fetched, **wind
(level/lags/ramp), net interconnector flow and gas/CCGT** (`fetch_bmrs.fetch_generation`
→ `Drivers/` → `add_driver_features`). Wind is negatively correlated with price as
expected. On a single Q1-2024 window these add negligible P&L over price/demand/time —
the imbalance price is highly autoregressive short-term — a finding to re-test across
regimes. Still to add: solar, carbon, weather, outages; SHAP attribution.

### 3. Convert forecast → trading decision
Not `forecast = £X/MWh`, but `forecast distribution → expected opportunity → optimal action`,
subject to: capacity, SoC, charge/discharge efficiency, max power, degradation cost,
transaction cost, min/max SoC, and (ideally) forecast uncertainty.

Status: `decision.py` (heuristic edge-vs-cost policy, with edge-proportional and
**calibrated-probability** trade sizing — `ConfidenceSizing`, tuned on validation by
`tuning.tune_confidence`) + `simulate.py` (enforces all listed constraints). Horizon and sizing are
tuned on validation. `optimize.py` adds a **perfect-foresight LP dispatch** (HiGHS) that
respects every constraint — the **true upper bound**. Across 2 years the tuned ML policy
captures **56% of the LP optimum** (vs 72% of the weaker myopic reference). `mpc.py` adds
a **receding-horizon (MPC)** policy feeding the forecast path into the rolling LP. Key
finding: with an oracle path it reaches ~LP, but with the *real* forecast it UNDERPERFORMS
the myopic heuristic — feeding a point forecast into an LP amplifies forecast error.
`mpc.py` also adds a **robust MPC** knob (`horizon_decay` + an optional diurnal-climatology
prior) that blends the forecast toward a prior at far horizons. Tested honestly: shrinking
toward *persistence* hurts (it removes the daily swing the battery arbitrages); shrinking
toward the *climatology* stops the bleeding but still does not beat plain MPC — validation
selects `decay=1.0`. Conclusion: at this forecast quality, horizon-trust robustification
does **not** close the gap; the real levers are a better/calibrated forecast or a
**chance-constrained / scenario-based stochastic** LP over a forecast *distribution*.
Confidence sizing was the cheap version of "respect the uncertainty" and is an honest
negative: over the 7-quarter walk-forward it earns £120k vs the heuristic's £126k (53.5%
vs 56.1% capture), validation rejects it in 6/7 quarters, and the one quarter it was
selected it lost £6.3k out-of-sample. The edge gate already filters the low-probability
trades, so the probability adds little at the margin; the heuristic stays the default.

### 4. Measure the commercial outcome
Aim to be able to say: "Backtested across X months, £X/MWh average gross value,
Sharpe X, max drawdown X%, Y% over benchmark." **Do not manufacture numbers.**
Compare strategies: naïve forecast, statistical, ML, optimisation, benchmark battery.

Status: `evaluate.py` computes P&L, £/MWh, Sharpe, drawdown, hit rate.
`benchmarks.py` provides a perfect-foresight *myopic* reference + naïve baseline.
`robustness.py` runs an **expanding-window walk-forward across every quarter** — on
2 years of real data (2023Q2–2024Q4) the ML strategy is profitable in 7/7 quarters,
beats naïve in 6/7, and captures ~72% of the myopic-perfect ceiling, with 2024Q1 a
clear weak regime (7% of the myopic reference, 5% of the LP optimum). ML vs optimisation
(LP, MPC) is now compared; a statistical baseline is still to add.

### 5. Risk analysis
Beyond P&L: volatility, max drawdown, downside risk, exposure, VaR, stress scenarios,
sensitivity to forecast errors, performance in extreme volatility.

Status: `risk.py` computes VaR, **CVaR/expected shortfall**, Sortino, downside deviation,
drawdown depth **and duration**, skew/kurtosis, exposure; runs a **forecast-error
sensitivity** sweep (P&L vs injected forecast noise) and a **regime stress** attribution
(high/low volatility, price spikes, negative prices), attributing **realised cash flow
separately from mark-to-market**. On 2024 test data: Sharpe ~16, Sortino ~20, fat right
tail (skew +1.3, kurtosis 14); price spikes (15% of periods) generate ~63% of realised
P&L. Negative-price periods earn **positive realised cash (+£0.5k)** — the strategy
correctly charges when paid to consume — while their −£7.7k mark-to-market is a transient
inventory revaluation, not a loss (an earlier MtM-inclusive view misread this). P&L decays
to zero at ~£80/MWh forecast noise. Still to add: VaR term structure, extreme-scenario replays.

### Reporting — performance dashboard
`dashboard.py` renders the Stage 4/5 outputs (walk-forward, capture vs the LP optimum,
forecast + calibration metrics, risk) into one self-contained HTML dashboard, and adds a
**live** view: the latest BMRS periods replayed out-of-sample, per hour, against the
hindsight LP optimum (running P&L, current decision, SoC, realised vs expected, rolling
capture), with scheduled regeneration (`--live --every N`). Still a replay on outturn
data, not an execution record — real-time input availability is not modelled.

## What is deliberately NOT done yet
Real-data results now exist (2023–24 BMRS; see [RESULTS.md](RESULTS.md)) — the market
CSVs themselves stay out of the repo and are re-fetched with `fetch_bmrs.py`. Still open:
- **Live trading.** The dashboard's live view is a replay on outturn data, not an
  execution record; real-time input availability, execution and settlement are not modelled.
- **Scenario-based / chance-constrained stochastic dispatch** — the remaining lever for the
  gap to the LP optimum, after robust MPC and confidence sizing both came out negative.
- **More drivers:** wind, interconnector flow and gas (CCGT output) are in; solar, system
  imbalance volume, gas price, carbon, weather and outages are not. No SHAP attribution yet.
- **A statistical forecast baseline** for the strategy comparison.
- **Risk:** VaR term structure and explicit extreme-scenario replays.
- **Coverage:** one battery configuration, one market, two years.

## Anti-goal
Not "I trained XGBoost/LSTM/Transformer to predict prices with 97% accuracy."
Statistical accuracy ≠ money. Optimise for commercial value after costs and risk.
