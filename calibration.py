"""Stage 1 — calibrated probabilistic forecasting.

A random forest's ``predict_proba`` is a vote share, not a probability: it is squeezed
away from 0/1 and (with ``class_weight="balanced"``) shifted off the base rate. Before a
probability can size a trade it has to *mean* something — "of the periods I call 70%,
about 70% pay". This module makes it so and measures whether it worked.

Leakage discipline (three disjoint, chronological windows):

    fit window  -> base classifier is trained here, and ONLY here
    cal window  -> the calibration map (isotonic / sigmoid) is fitted here on the frozen
                   classifier's out-of-sample scores — never on the fit window, never on test
    test window -> reliability / Brier are reported here; nothing is fitted or selected

``purge`` drops the last ``horizon`` rows of a window whose forward-looking label would
otherwise be computed from prices inside the *next* window.

Two classifiers are calibrated, one per trade side, on ``labels.profitable_trade``:
P(charging now pays net of costs) and P(discharging now pays net of costs) — the realised
counterparts of the two edges ``decision.decide`` computes from the point forecast.

Run ``python calibration.py`` for the real-data reliability report (needs market CSVs).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, roc_auc_score

from config import BatteryConfig, TradingConfig
from forecasting import fit_classifier
from labels import profitable_trade

SIDES = ("charge", "discharge")
METHODS = ("isotonic", "sigmoid")


def purge(index: pd.Index, horizon: int) -> pd.Index:
    """Drop the last ``horizon`` rows of a chronological window: their forward label is
    built from prices ``horizon`` periods ahead, i.e. from inside the next window."""
    return index[:-horizon] if horizon > 0 else index


def fit_calibrator(clf, X_cal, y_cal, method: str = "isotonic") -> CalibratedClassifierCV:
    """Fit a calibration map on top of an already-fitted classifier WITHOUT refitting it.

    ``FrozenEstimator`` guarantees the base model is untouched, so the calibration window
    stays out-of-sample for the classifier (the modern replacement for ``cv="prefit"``).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    cal = CalibratedClassifierCV(FrozenEstimator(clf), method=method)
    cal.fit(X_cal, np.asarray(y_cal).astype(int))
    return cal


def positive_proba(model, X) -> np.ndarray:
    """P(class 1), robust to a model that only ever saw one class."""
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(X))
    return proba[:, classes.index(1)]


def expected_calibration_error(y_true, prob, n_bins: int = 10) -> float:
    """ECE: the sample-weighted mean |observed frequency - mean predicted probability|
    over equal-width probability bins. 0 = perfectly calibrated."""
    y_true, prob = np.asarray(y_true, dtype=float), np.asarray(prob, dtype=float)
    if len(prob) == 0:
        return 0.0
    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - prob[m].mean())
    return float(ece)


def reliability_curve(y_true, prob, n_bins: int = 10) -> pd.DataFrame:
    """Reliability table over equal-width bins: mean predicted probability, observed
    frequency and count per non-empty bin. A calibrated model lies on the diagonal."""
    y_true, prob = np.asarray(y_true, dtype=float), np.asarray(prob, dtype=float)
    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rows.append({"bin": b, "mean_predicted": float(prob[m].mean()),
                         "observed": float(y_true[m].mean()), "count": int(m.sum())})
    return pd.DataFrame(rows, columns=["bin", "mean_predicted", "observed", "count"])


@dataclass
class CalibrationReport:
    """Before/after scores on a held-out window. Lower Brier/ECE is better; AUC is shown
    because calibration is (near-)monotone and so should leave ranking roughly unchanged.
    ``brier_base_rate`` is the score of always predicting the window's base rate — the
    no-skill reference a useful probabilistic forecast has to beat."""
    side: str
    method: str
    n: int
    base_rate: float
    brier_raw: float
    brier_cal: float
    brier_base_rate: float
    ece_raw: float
    ece_cal: float
    auc_raw: float
    auc_cal: float

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def calibration_report(y_true, p_raw, p_cal, side: str = "", method: str = "") -> CalibrationReport:
    y = np.asarray(y_true).astype(int)
    p_raw, p_cal = np.asarray(p_raw, dtype=float), np.asarray(p_cal, dtype=float)
    base = float(y.mean()) if len(y) else float("nan")
    both = len(np.unique(y)) == 2
    return CalibrationReport(
        side=side, method=method, n=int(len(y)), base_rate=base,
        brier_raw=float(brier_score_loss(y, p_raw)),
        brier_cal=float(brier_score_loss(y, p_cal)),
        brier_base_rate=float(np.mean((base - y) ** 2)),
        ece_raw=expected_calibration_error(y, p_raw),
        ece_cal=expected_calibration_error(y, p_cal),
        auc_raw=float(roc_auc_score(y, p_raw)) if both else float("nan"),
        auc_cal=float(roc_auc_score(y, p_cal)) if both else float("nan"),
    )


def select_method(clf, X_a, y_a, X_b, y_b, methods=METHODS) -> str:
    """Choose isotonic vs sigmoid: fit each on slice A, score Brier on the later slice B.
    Both slices must lie inside the calibration (validation) window — never test."""
    scores = {}
    for m in methods:
        cal = fit_calibrator(clf, X_a, y_a, m)
        scores[m] = brier_score_loss(np.asarray(y_b).astype(int), positive_proba(cal, X_b))
    return min(scores, key=scores.get)


@dataclass
class SideModel:
    side: str
    clf: object          # base classifier, fitted on the fit window only
    calibrated: object   # frozen clf + calibration map fitted on the cal window only
    method: str


class ConfidenceModel:
    """Calibrated P(trade pays) for both sides. ``predict`` returns aligned Series."""

    def __init__(self, sides: dict[str, SideModel]):
        self.sides = sides

    def predict(self, X: pd.DataFrame, calibrated: bool = True):
        out = []
        for side in SIDES:
            sm = self.sides[side]
            model = sm.calibrated if calibrated else sm.clf
            out.append(pd.Series(positive_proba(model, X), index=X.index, name=side))
        return out[0], out[1]


def side_labels(df: pd.DataFrame, batt: BatteryConfig, trade: TradingConfig,
                horizon: int) -> dict[str, pd.Series]:
    costs = trade.transaction_cost_per_mwh + batt.degradation_cost_per_mwh
    return {s: profitable_trade(df, batt.efficiency_one_way, costs, horizon, s) for s in SIDES}


def fit_confidence_model(df: pd.DataFrame, X: pd.DataFrame, batt: BatteryConfig,
                         trade: TradingConfig, fit_idx: pd.Index, cal_idx: pd.Index,
                         horizon: int, method: str | dict | None = None,
                         base_models: dict | None = None) -> ConfidenceModel:
    """Train the base classifiers on ``fit_idx`` and calibrate them on ``cal_idx``.

    ``fit_idx`` must end before ``cal_idx`` starts; both are purged of the last ``horizon``
    rows so no label reaches into the following window. ``method`` is a single name, a
    per-side dict, or None to pick per side by Brier on the later half of ``cal_idx``
    (map fitted on the earlier half), after which the map is refitted on all of it.
    ``base_models`` lets a caller reuse classifiers already fitted on the same ``fit_idx``.
    """
    if len(fit_idx) and len(cal_idx) and fit_idx[-1] >= cal_idx[0]:
        raise ValueError("fit window must end before the calibration window starts")
    labels = side_labels(df, batt, trade, horizon)
    fit_p, cal_p = purge(fit_idx, horizon), purge(cal_idx, horizon)
    sides = {}
    for side in SIDES:
        y = labels[side]
        fi = fit_p[y.loc[fit_p].notna()]
        ci = cal_p[y.loc[cal_p].notna()]
        clf = (base_models or {}).get(side) or fit_classifier(X.loc[fi], y.loc[fi].astype(int))
        m = method.get(side) if isinstance(method, dict) else method
        if m is None:
            half = len(ci) // 2
            a, b = ci[:max(half - horizon, 1)], ci[half:]   # purge the A|B boundary too
            m = select_method(clf, X.loc[a], y.loc[a], X.loc[b], y.loc[b])
        sides[side] = SideModel(side, clf, fit_calibrator(clf, X.loc[ci], y.loc[ci], m), m)
    return ConfidenceModel(sides)


def evaluate_calibration(model: ConfidenceModel, df: pd.DataFrame, X: pd.DataFrame,
                         batt: BatteryConfig, trade: TradingConfig, eval_idx: pd.Index,
                         horizon: int):
    """Score raw vs calibrated probabilities on a held-out window. Returns
    ``({side: CalibrationReport}, {side: {"raw": curve, "cal": curve}})``."""
    labels = side_labels(df, batt, trade, horizon)
    reports, curves = {}, {}
    for side in SIDES:
        y = labels[side]
        ei = eval_idx[y.loc[eval_idx].notna()]
        sm = model.sides[side]
        p_raw = positive_proba(sm.clf, X.loc[ei])
        p_cal = positive_proba(sm.calibrated, X.loc[ei])
        reports[side] = calibration_report(y.loc[ei], p_raw, p_cal, side, sm.method)
        curves[side] = {"raw": reliability_curve(y.loc[ei], p_raw),
                        "cal": reliability_curve(y.loc[ei], p_cal)}
    return reports, curves


def print_reports(reports: dict, title: str) -> None:
    print(title)
    print(f"{'side':<11}{'method':>9}{'n':>7}{'base':>7}{'Brier raw':>11}{'Brier cal':>11}"
          f"{'no-skill':>10}{'ECE raw':>9}{'ECE cal':>9}{'AUC raw':>9}{'AUC cal':>9}")
    for r in reports.values():
        print(f"{r.side:<11}{r.method:>9}{r.n:>7}{r.base_rate:>7.2f}{r.brier_raw:>11.4f}"
              f"{r.brier_cal:>11.4f}{r.brier_base_rate:>10.4f}{r.ece_raw:>9.4f}"
              f"{r.ece_cal:>9.4f}{r.auc_raw:>9.3f}{r.auc_cal:>9.3f}")


def plot_reliability(curves: dict, reports: dict, out_path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(curves), figsize=(6.2 * len(curves), 5.2), squeeze=False)
    for ax, (side, c) in zip(axes[0], curves.items()):
        r = reports[side]
        ax.plot([0, 1], [0, 1], color="#5a6a64", lw=1, ls="--", label="perfectly calibrated")
        ax.plot(c["raw"]["mean_predicted"], c["raw"]["observed"], "o-", color="#b4552d",
                label=f"raw RF (Brier {r.brier_raw:.4f}, ECE {r.ece_raw:.3f})")
        ax.plot(c["cal"]["mean_predicted"], c["cal"]["observed"], "o-", color="#0b6b5f",
                label=f"{r.method} (Brier {r.brier_cal:.4f}, ECE {r.ece_cal:.3f})")
        ax.set_title(f"P({side} now pays net of costs) — held-out test window")
        ax.set_xlabel("predicted probability")
        ax.set_ylabel("observed frequency")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def run(horizon: int = 4, train_frac: float = 0.6, val_frac: float = 0.2):
    """Real-data report: fit on train, calibrate on validation, score on unseen test."""
    from pathlib import Path

    from config import load_battery_config, load_trading_config
    from data_pipeline import assemble_market_data
    from features import active_feature_columns, build_features

    batt, trade = load_battery_config(), load_trading_config()
    df = assemble_market_data()
    feats = build_features(df)
    X = feats[active_feature_columns(feats)]
    valid_idx = X.index[X.notna().all(axis=1)]
    n = len(valid_idx)
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    train_idx, val_idx, test_idx = valid_idx[:a], valid_idx[a:b], valid_idx[b:]

    model = fit_confidence_model(df, X, batt, trade, train_idx, val_idx, horizon)
    reports, curves = evaluate_calibration(model, df, X, batt, trade, test_idx, horizon)
    print_reports(reports, f"\nCalibration on the held-out test window (h={horizon}; base "
                           f"classifier fit on train, map fit on validation):")
    out = Path(__file__).resolve().parent / "figs" / "calibration_reliability.png"
    out.parent.mkdir(exist_ok=True)
    plot_reliability(curves, reports, out)
    print(f"\nSaved plot -> {out}")
    return reports, curves


if __name__ == "__main__":
    run()
