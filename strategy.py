"""Stage 3 glue — turn a fitted forecasting model into per-period trade requests.

(This file previously ran the entire pipeline at import time and mixed feature building,
labelling and a hand-written rule. That has been decomposed into config/data_pipeline/
features/labels/forecasting/decision/simulate. This module now does one thing.)
"""
from __future__ import annotations

import pandas as pd

from config import BatteryConfig, TradingConfig
from decision import ConfidenceSizing, decide


def forecast_requests(forecast: pd.Series, df: pd.DataFrame,
                      batt: BatteryConfig, trade: TradingConfig,
                      size_scale: float = 0.0,
                      prob_charge: pd.Series | None = None,
                      prob_discharge: pd.Series | None = None,
                      confidence: ConfidenceSizing | None = None) -> pd.Series:
    """Convert a forecast-change Series into signed requests (battery-side kWh).

    With ``confidence`` set, ``prob_charge`` / ``prob_discharge`` (calibrated probabilities
    that a trade on that side pays, aligned to ``forecast.index``) scale each trade's size.
    """
    idx = forecast.index
    use_conf = confidence is not None
    if use_conf and (prob_charge is None or prob_discharge is None):
        raise ValueError("confidence sizing needs prob_charge and prob_discharge")
    ssp, sbp = df["SystemSellPrice"], df["SystemBuyPrice"]
    reqs = {
        t: decide(float(forecast.loc[t]), float(ssp.loc[t]), float(sbp.loc[t]),
                  batt, trade, size_scale=size_scale,
                  prob_charge=float(prob_charge.loc[t]) if use_conf else None,
                  prob_discharge=float(prob_discharge.loc[t]) if use_conf else None,
                  confidence=confidence).request_kwh
        for t in idx
    }
    return pd.Series(reqs).reindex(idx).fillna(0.0)


def model_requests(model, X: pd.DataFrame, df: pd.DataFrame,
                   batt: BatteryConfig, trade: TradingConfig,
                   size_scale: float = 0.0,
                   prob_charge: pd.Series | None = None,
                   prob_discharge: pd.Series | None = None,
                   confidence: ConfidenceSizing | None = None) -> pd.Series:
    """Predict forward price change from ``X`` and convert each to a signed request.

    ``X`` and ``df`` share the same (test) index. Returns battery-side kWh requests.
    ``size_scale`` enables edge-proportional sizing and ``confidence`` (with the two
    probability Series) enables calibrated-probability sizing — see ``decision.decide``.
    """
    forecast = pd.Series(model.predict(X), index=X.index)
    return forecast_requests(forecast, df, batt, trade, size_scale=size_scale,
                             prob_charge=prob_charge, prob_discharge=prob_discharge,
                             confidence=confidence)
