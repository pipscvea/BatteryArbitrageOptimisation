"""Stage 3 — convert a forecast into a trading decision.

The forecast alone is not a strategy. Here we turn a predicted forward price change into
an *expected round-trip edge* (£/MWh, net of efficiency loss and costs) and only trade
when that edge clears ``min_edge_per_mwh``. Physical feasibility (SoC / power limits) is
enforced downstream in ``simulate.py``; this layer decides intent and desired volume.

Returned request (kWh, per settlement period):
    > 0  => charge  (buy from grid now, expecting to discharge higher later)
    < 0  => discharge (sell to grid now, expecting to recharge cheaper later)
    0    => hold
"""
from __future__ import annotations

from dataclasses import dataclass

from config import BatteryConfig, TradingConfig


@dataclass(frozen=True)
class ConfidenceSizing:
    """Probability-to-volume ramp for confidence-based sizing.

    The traded fraction is 0 at or below ``p_min``, 1 at or above ``p_full`` and linear in
    between — so volume is monotone non-decreasing in the (calibrated) probability that
    the trade pays. ``p_full <= p_min`` degenerates to a pure probability gate (all-or-
    nothing at ``p_min``). Both parameters are tuned on validation (``tuning.py``).
    """
    p_min: float = 0.5
    p_full: float = 1.0

    def fraction(self, prob: float) -> float:
        if prob != prob:                      # NaN probability => no confidence => no trade
            return 0.0
        if self.p_full <= self.p_min:
            return 1.0 if prob >= self.p_min else 0.0
        return min(max((prob - self.p_min) / (self.p_full - self.p_min), 0.0), 1.0)


@dataclass
class Decision:
    request_kwh: float   # signed: +charge / -discharge / 0 hold
    expected_edge: float  # £/MWh net edge that justified the trade (0 if hold)


def _mwh(kwh: float) -> float:
    return kwh / 1000.0


def _sized_volume(edge: float, batt: BatteryConfig, trade: TradingConfig,
                  size_scale: float) -> float:
    """Confidence-proportional volume: ramp from 0 at the min-edge gate up to full power
    once the edge exceeds the gate by ``size_scale`` £/MWh. ``size_scale <= 0`` restores
    all-or-nothing sizing (full power the moment the gate is cleared)."""
    full = batt.max_energy_per_period_kwh
    if size_scale <= 0:
        return full
    frac = (edge - trade.min_edge_per_mwh) / size_scale
    return full * min(max(frac, 0.0), 1.0)


def decide(forecast_change: float, price_sell: float, price_buy: float,
           batt: BatteryConfig, trade: TradingConfig, size_scale: float = 0.0,
           prob_charge: float | None = None, prob_discharge: float | None = None,
           confidence: ConfidenceSizing | None = None) -> Decision:
    """Decision from a single forecast of the forward price change (£/MWh).

    charge edge  = eff * E[future_sell] - buy_now - costs
    discharge edge = sell_now - E[future_buy] / eff - costs
    where E[future] = current + forecast_change. Volume scales with the edge above the
    gate when ``size_scale > 0`` (trade bigger on stronger signals), else full power.

    Confidence sizing: when ``confidence`` is given, the volume is additionally multiplied
    by ``confidence.fraction(p)`` where ``p`` is the calibrated probability that a trade on
    the chosen side pays net of costs (``prob_charge`` / ``prob_discharge``). The forecast
    still picks the side and must still clear the edge gate; the probability only scales
    the size (down to zero). ``confidence=None`` reproduces the previous behaviour exactly.
    """
    eff = batt.efficiency_one_way
    costs = trade.transaction_cost_per_mwh + batt.degradation_cost_per_mwh
    exp_future_sell = price_sell + forecast_change
    exp_future_buy = price_buy + forecast_change

    charge_edge = eff * exp_future_sell - price_buy - costs
    discharge_edge = price_sell - exp_future_buy / eff - costs

    if charge_edge >= trade.min_edge_per_mwh and charge_edge >= discharge_edge:
        side, edge, prob = +1.0, charge_edge, prob_charge
    elif discharge_edge >= trade.min_edge_per_mwh:
        side, edge, prob = -1.0, discharge_edge, prob_discharge
    else:
        return Decision(request_kwh=0.0, expected_edge=0.0)

    volume = _sized_volume(edge, batt, trade, size_scale)
    if confidence is not None:
        if prob is None:
            raise ValueError("confidence sizing needs prob_charge and prob_discharge")
        volume *= confidence.fraction(float(prob))
    if volume <= 0.0:
        return Decision(request_kwh=0.0, expected_edge=0.0)
    return Decision(side * volume, edge)
