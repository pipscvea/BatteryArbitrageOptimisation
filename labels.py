"""Stage 1 — forward-looking forecast targets.

These are the ONLY place forward information (``shift(-h)``) is allowed. Because the
target looks forward and every feature looks backward, a chronological train/test split
gives an honest, leakage-free estimate of out-of-sample performance.

We deliberately forecast *commercially meaningful* quantities rather than "the next
price": the forward arbitrage edge, its direction, and — the trading-oriented one — the
probability that the next period offers a spread large enough to justify a trade.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def forward_price_change(df: pd.DataFrame, horizon: int = 1, price_col: str = "SystemSellPrice"):
    """Regression target: price change over the next ``horizon`` periods (£/MWh)."""
    return df[price_col].shift(-horizon) - df[price_col]


def forward_arbitrage_edge(df: pd.DataFrame, efficiency: float, horizon: int = 1):
    """Regression target: gross £/MWh from buying now and selling ``horizon`` ahead.

    Buy at the current System Buy Price, sell at the future System Sell Price, losing the
    one-way efficiency on the way in. Positive => a charge-now/sell-later opportunity.
    (Costs are applied later in the decision layer, not baked into the label.)
    """
    future_sell = df["SystemSellPrice"].shift(-horizon)
    return future_sell * efficiency - df["SystemBuyPrice"]


def forward_price_path(df: pd.DataFrame, window: int, price_col: str = "SystemSellPrice"):
    """Multi-output target for MPC: the price *change* at each of the next ``window``
    periods, ``[SSP(t+1)-SSP(t), ..., SSP(t+W)-SSP(t)]``. Predicting these and adding the
    current price reconstructs a forecast price path to plan the rolling LP over."""
    cur = df[price_col]
    return pd.concat(
        {f"d{k}": cur.shift(-k) - cur for k in range(1, window + 1)}, axis=1
    )


def forward_direction(df: pd.DataFrame, horizon: int = 1, price_col: str = "SystemSellPrice"):
    """Classification target: sign of the forward price change (-1 / 0 / +1)."""
    return np.sign(forward_price_change(df, horizon, price_col)).astype("Int64")


def tradeable_move(df: pd.DataFrame, efficiency: float, edge_threshold: float,
                   horizon: int = 1) -> pd.Series:
    """Probabilistic target (Stage 1 headline): 1 if the next period's arbitrage edge
    exceeds ``edge_threshold`` £/MWh, else 0.

    Training a *classifier* on this and using ``predict_proba`` yields:
        "P(next period offers a spread large enough to justify a battery trade)".
    """
    edge = forward_arbitrage_edge(df, efficiency, horizon)
    return (edge > edge_threshold).astype(int)


def forward_discharge_edge(df: pd.DataFrame, efficiency: float, horizon: int = 1):
    """Mirror of ``forward_arbitrage_edge`` for the sell-now side: gross £/MWh from
    discharging now and buying the energy back ``horizon`` ahead (paying the one-way
    efficiency on the way back in). Positive => a sell-now/recharge-later opportunity."""
    future_buy = df["SystemBuyPrice"].shift(-horizon)
    return df["SystemSellPrice"] - future_buy / efficiency


def profitable_trade(df: pd.DataFrame, efficiency: float, costs_per_mwh: float,
                     horizon: int = 1, side: str = "charge") -> pd.Series:
    """Classification target for confidence sizing: 1 if a trade on ``side`` opened now
    would be profitable NET of ``costs_per_mwh`` once closed ``horizon`` periods ahead.

    These are exactly the realised versions of the two edges ``decision.decide`` computes
    from the forecast, so a calibrated classifier on this target answers "how likely is
    the trade the heuristic is about to place to actually pay?". Rows whose forward price
    is unknown are NaN (not 0), so callers must drop them rather than train on a fake label.
    """
    if side == "charge":
        edge = forward_arbitrage_edge(df, efficiency, horizon)
    elif side == "discharge":
        edge = forward_discharge_edge(df, efficiency, horizon)
    else:
        raise ValueError(f"side must be 'charge' or 'discharge', got {side!r}")
    return (edge > costs_per_mwh).astype(float).where(edge.notna())
