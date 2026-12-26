# Battery Energy Storage Trading & Arbitrage Strategy — Results

*A quantitative trading strategy for short-term UK electricity markets: forecast
price/imbalance opportunities, convert forecasts into battery charge/discharge decisions
under realistic operating constraints, and evaluate the risk-adjusted commercial outcome.*

The question the whole project is built to answer is **not** "how accurate is the price
forecast?" but **"does the forecast produce a commercially useful trading signal after
constraints, costs and risk?"**

---

## 1. Setup

| | |
|---|---|
| **Market** | GB electricity imbalance (cash-out) prices, via the Elexon BMRS Insights API |
| **Data** | 2 years, 2023–2024, half-hourly (≈35,000 settlement periods) |
| **Signals** | System Sell/Buy Price (DISEBSP), transmission demand (ITSDO), and fundamental drivers: wind, net interconnector flow, gas/CCGT (FUELINST) |
| **Asset** | 2 MWh / 1 MW battery (0.5C), 95% one-way efficiency (~90% round-trip), min/max SoC 5–95%, £2/MWh degradation, £0.5/MWh transaction cost |
| **Evaluation** | Strictly out-of-sample: features look backward, the label looks forward, splits are chronological, and tuning happens on a validation window never touched by the test |

## 2. Method — an eight-step pipeline

```
market data → drivers → probabilistic forecast → decision → optimisation → P&L → walk-forward robustness → risk analysis
```

1. **Forecast (Stage 1).** A random forest predicts the forward price change over a tuned
   horizon; a companion classifier estimates *P(next period offers a tradeable move)*.
2. **Drivers (Stage 2).** Wind (level/lag/ramp), interconnector flow and gas are merged and
   engineered as features. Wind correlates −0.23 with price, as expected.
3. **Decision (Stage 3).** Forecasts are converted to an expected round-trip **edge**;
   trades fire only when the edge clears a commercial gate, with optional confidence sizing.
4. **Simulation.** A constraint-respecting simulator (capacity, SoC, power, efficiency,
   costs, degradation) produces a mark-to-market equity curve.
5. **Optimisation (Stage 3).** A perfect-foresight **LP** gives the true optimal dispatch
   (upper bound); a receding-horizon **MPC** feeds forecasts into the same LP causally.
6. **Commercial outcome (Stage 4).** P&L, £/MWh, Sharpe vs benchmarks.
7. **Robustness (Stage 4).** Expanding-window walk-forward across every quarter.
8. **Risk (Stage 5).** Tail metrics, forecast-error sensitivity, regime stress.

## 3. Headline results

### Multi-regime robustness (walk-forward, 2 years)
Train on all prior data, test on each quarter, out-of-sample.

| metric | value |
|---|---|
| Profitable quarters | **7 / 7** |
| Beats naïve baseline | 6 / 7 |
| ML total P&L | **£126,165** |
| LP optimum (true ceiling) | £224,967 |
| **Capture of the optimum** | **56%** |
| Mean quarter Sharpe | 13.0 |
| Worst quarter | 2024Q1 (£1,165; 5% capture) |

![Walk-forward robustness](figs/robustness_walkforward.png)

The strategy sits between the naïve floor and the LP ceiling in every quarter; the
cumulative curve rises steadily with a visible flat spot in the weak 2024Q1 regime.

### Strategy comparison (single tuned test window)

| strategy | P&L | Sharpe | note |
|---|---|---|---|
| LP optimum | £48,013 | 24.8 | perfect-foresight upper bound |
| Perfect-foresight myopic | £37,120 | 19.6 | reference, not a bound |
| **ML forecast (tuned heuristic)** | **£28,796** | 15.4 | the deployed strategy |
| ML + calibrated confidence sizing | £29,589 | 16.0 | *not* selected by validation — see §5 |
| MPC (forecast + rolling LP) | £9,200 | 4.8 | see finding below |
| Naïve time-of-day | £9,346 | 3.9 | zero-forecast baseline |

### Risk profile (Stage 5)

| | |
|---|---|
| Sharpe / Sortino | ~16 / ~20 |
| VaR₉₅ / CVaR₉₅ (per period) | £37 / £71 |
| Max drawdown / duration | 0.6% / ~166 periods |
| P&L distribution | right-skewed (skew +1.3, excess kurtosis 14) |
| Exposure | trades ~87% of periods |

![Risk analysis](figs/risk_analysis.png)

## 4. Findings that matter more than the P&L

**1. Complexity does not automatically create value.** The receding-horizon MPC — the most
sophisticated policy — *underperformed the simple edge heuristic* and barely beat naïve.
Feeding a **point** forecast into an optimiser makes it over-confident: it commits fully to
forecast paths that are wrong, and the errors compound. With a *perfect* forecast the same
MPC reaches the LP optimum (verified), so the machinery is right — the limitation is
forecast quality, not the optimiser. A **robust MPC** (blending the forecast toward a prior
at far horizons — persistence, then the diurnal climatology) was then tried and *tuned on
validation*: it does **not** recover the gap (validation selects no blending). At this
forecast quality the selective heuristic wins, and horizon-trust shrinkage is the wrong
knob — the real levers are a better/calibrated forecast or a chance-constrained /
scenario-based stochastic LP. The lesson: **optimisation only pays once the forecast is
good and its uncertainty is properly modelled.**

**2. Forecast accuracy ≠ P&L, quantified.** Injecting Gaussian noise into the forecast
degrades P&L smoothly to zero at ~£80/MWh of noise — a direct, monetised measure of how
much the strategy leans on forecast quality.

**3. The money is in the spikes.** Price-spike periods are 15% of the sample but generate
~63% of realised P&L. The strategy is, in effect, a spike-capture engine.

**4. Fundamentals add little *short-term*.** Wind/gas/interconnector features barely move
P&L over price/demand/time on these windows — the imbalance price is highly
autoregressive, so recent price dominates. An honest null result worth re-testing across
more regimes and with richer drivers (solar, weather, outages).

**5. Read realised cash, not mark-to-market.** Negative-price periods first appeared to
lose money; decomposition showed the strategy correctly charges (is *paid* to consume) for
**positive realised cash**, and the apparent loss was transient inventory revaluation. A
reminder that P&L attribution must separate realised from unrealised.

**6. A more honest probability is not automatically a more profitable one.** Calibrating
*P(trade pays)* works as intended (Brier and ECE improve out-of-sample), but sizing trades
by it does **not** robustly beat the all-or-nothing edge gate — see §5.

## 5. Calibrated probabilistic forecast & confidence sizing (issue #15)

**What was built.** Two classifiers — *P(charging now pays net of costs)* and
*P(discharging now pays net of costs)*, the realised counterparts of the two edges the
decision layer computes — are calibrated (isotonic or sigmoid, chosen by Brier) and the
calibrated probability scales trade volume through a `(p_min, p_full)` ramp.

**Leakage control.** Base classifier fit on the *train* window only; calibration map fit
on *validation* only (frozen base model); the ramp is tuned on the *second half* of
validation using a map fitted on the *first half*; every window is purged of its last `h`
labels (which would otherwise be built from prices in the next window). "No confidence
sizing" is always a candidate, so validation is free to reject the idea. Test is never
touched. (The same purge is now applied to the existing regressor fits, which is why the
headline figures above moved by <1% versus the previous write-up.)

**Calibration works — modestly.** Held-out test window (7,003 periods, h = 4):

| side | method | Brier raw → calibrated | no-skill Brier | ECE raw → calibrated | AUC |
|---|---|---|---|---|---|
| charge | isotonic | 0.1855 → **0.1839** | 0.2286 | 0.040 → **0.024** | 0.77 |
| discharge | isotonic | 0.2005 → **0.1971** | 0.2328 | 0.064 → **0.027** | 0.73 |

Across the walk-forward, calibration improves Brier in **6 / 7** quarters (mean 0.1993 →
0.1955; ECE 0.080 → 0.068). It is not uniform across sides, though: pooled over all
30,762 walk-forward predictions the charge side improves clearly (Brier 0.2030 → 0.1920,
ECE 0.107 → 0.024) while the discharge side gets slightly *worse* (0.1956 → 0.1990, ECE
0.019 → 0.042) — its raw scores were already well calibrated, and a map fitted on a short
recent window adds noise. The gain is real but small; AUC is essentially unchanged, as
expected of a monotone map.

![Reliability curves](figs/calibration_reliability.png)

**Confidence sizing does not beat the heuristic.** Walk-forward, same forecast, sizing
tuned only on pre-quarter history:

| | P&L | capture of LP | mean Sharpe | worst-quarter drawdown | £/MWh |
|---|---|---|---|---|---|
| Heuristic (deployed) | **£126,165** | **56.1%** | **13.04** | 0.51% | 26.93 |
| Calibrated confidence sizing (always on) | £120,439 | 53.5% | 12.65 | 0.47% | 28.43 |
| …only where validation selects it | £119,828 | 53.3% | — | — | — |

Confidence sizing wins on P&L in 2 / 7 quarters, on Sharpe in 3 / 7, on drawdown in 2 / 7.
On the single tuned test window it is slightly *ahead* (£29,589 vs £28,796, drawdown
0.32% vs 0.64%) — but validation did **not** select it there, so that is a result to
report, not a result to claim. The uncalibrated-probability ablation (£29,029) sits in
between, i.e. calibration itself helps the sizing a little.

**Why.** (1) In 6 of 7 quarters validation's best ramp is the mildest one in the grid (a
gate at p ≥ 0.2) or none at all: the edge gate has already removed the low-probability
trades, so the probability carries little *extra* information at the margin. (2) The one
time validation chose an aggressive gate (p ≥ 0.5, tuned on the weak 2024Q1 regime) it
halved throughput in 2024Q2 and gave up £6.3k — a sizing rule tuned on a recent window
inherits that window's regime. (3) Value per MWh rises (26.9 → 28.4) but volume falls
more, and with costs this low, *volume at a positive edge* is what pays. Sizing down a
positive-expectation trade only helps if it frees capacity for a better one, and a 2 MWh /
1 MW battery cycling daily is rarely capacity-constrained in that way.

**Verdict.** The heuristic stays deployed; `confidence=None` remains the default. The
calibrated probabilities are kept as a forecast-quality diagnostic and as the input a
stochastic / chance-constrained dispatch would need.

## 6. Re-tuning the commercial gate (`min_edge_per_mwh`)

The gate — the minimum expected edge, net of costs, needed to open a trade — had been a
fixed £3/MWh. It is now tuned on validation (`tuning.tune_min_edge`, and jointly with
horizon and sizing in `tuning.sweep`), with the configured value always a candidate.

**Validation consistently wants a lower gate, and it helps a little out-of-sample.**
Walk-forward, same forecast, gate chosen only from pre-quarter history:

| | P&L | capture of LP | mean Sharpe | £/MWh |
|---|---|---|---|---|
| Configured gate (£3) | £126,165 | 56.1% | 13.04 | 26.93 |
| Validation-tuned gate | **£127,836** | **56.8%** | **13.22** | 25.87 |

Validation picks £0 in five quarters, £1 and £2 in the other two — never the default — and
the tuned gate wins on P&L and Sharpe in 6 / 7 quarters (it loses £522 in 2023Q2, the
quarter with the least history to tune on). On the single tuned test window the same
thing happens: validation selects £0 and test P&L goes from £28,796 to £29,324.

**But it is a +1.3% effect, not a new lever.** The response is flat near the bottom:
used as a fixed value in every quarter, gates of £0–£3 all land within 1% of each other
(£128.2k → £126.2k), and P&L only falls away meaningfully above £5 (£8: £119.6k, £20:
£83.6k). That table is a diagnostic, not a selection — choosing from it would be tuning
on test. A lower gate also trades ~6% more energy for a lower £/MWh, so the gain depends
on the £2/MWh degradation proxy being right; with costlier cycling it would shrink or
reverse. The edge already nets off costs, so "£0" still means "only trade a positive
expected edge".

**Verdict.** A real but small improvement. `TradingConfig.yaml` is left at £3 so the
headline figures in this document stay comparable; lowering it is a one-line change
whose expected benefit is about +1%.

## 7. Limitations

- One battery configuration; £ figures scale with size/power.
- Two years of one market (GB); results should be re-tested across more regimes.
- The deployed policy is a heuristic; the forecast is a point estimate, not a calibrated
  distribution; the horizon is fixed (tuned once, not per regime). The edge gate can now
  be tuned per window (§6) but the config default is unchanged.
- Backtest, not live: no real-time data latency, execution, or settlement reconciliation.

## 8. Next steps

1. **Robust/stochastic MPC** — respect forecast uncertainty (shrink far horizons, chance
   constraints) to close the ML→LP gap; the single biggest performance lever.
2. ~~Probabilistic forecast calibration + confidence sizing~~ — done (§5): calibration
   helps the probabilities, sizing by them does not beat the heuristic. The remaining idea
   is to feed the calibrated distribution into a scenario-based LP rather than a sizing ramp.
3. **Richer drivers + attribution** — solar, weather, outages, and SHAP to explain *why* a
   move is predicted.
4. **Risk extensions** — VaR term structure and explicit extreme-scenario replays.

---

*Reproduce: `pip install -r requirements.txt`, `python fetch_bmrs.py --from … --to …`, then
`python backtest.py` (single window), `python robustness.py` (walk-forward), `python
risk.py` (risk report), `python calibration.py` (reliability / Brier report). Pipeline plumbing is verified on synthetic data in `tests/`.*
