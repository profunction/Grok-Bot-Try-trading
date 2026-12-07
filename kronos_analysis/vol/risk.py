"""Live risk readout: next-day volatility, a vol-target weight, a stop distance, and a size.

The forecast uses only completed UTC days. Bars from the day still in progress are
ignored, so the readout is "as of the end of yesterday".
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from kronos_analysis.vol import models
from kronos_analysis.vol.realized import annualize, daily_realized

LIVE_HOURS = 17520
DEFAULT_MODEL = "har"
DEFAULT_STOP_SD = 2.0
DEFAULT_CAP = 1.0


def _complete_days(daily: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    today = now.floor("D")
    return daily[daily.index < today]


def risk_readout(
    hourly: pd.DataFrame,
    symbol: str,
    source: str,
    model: str = DEFAULT_MODEL,
    target_vol: float | None = None,
    stop_sd: float = DEFAULT_STOP_SD,
    cap: float = DEFAULT_CAP,
    equity: float | None = None,
    risk_pct: float | None = None,
    now=None,
) -> dict:
    if model not in models.MODEL_NAMES:
        raise ValueError(f"model must be one of {', '.join(models.MODEL_NAMES)}")
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    daily = _complete_days(daily_realized(hourly), now)
    if len(daily) < models.MIN_TRAIN + models.MONTH:
        raise ValueError(f"need at least {models.MIN_TRAIN + models.MONTH} complete days, got {len(daily)}")

    forecasts = {}
    for h in (1, 7):
        every = models.all_forecasts(daily, h)
        forecasts[h] = {name: float(values[-1]) for name, values in every.items()}

    var1 = forecasts[1][model]
    if not np.isfinite(var1) or var1 <= 0:
        raise RuntimeError(f"{model} produced no forecast for the last day")
    sd1 = math.sqrt(var1)
    ann1 = float(annualize(var1))
    history_ann = annualize(daily["rv"].dropna().to_numpy())
    if target_vol is None:
        target_vol = float(np.median(history_ann))
    weight = min(cap, target_vol / ann1)
    percentile = float(stats.percentileofscore(history_ann, ann1))
    from kronos_analysis.vol.study import TREND_LOOKBACKS, trend_score

    closes = daily["close"].ffill().to_numpy(dtype=float)
    score = float(trend_score(closes)[-1])
    votes = {str(lb): bool(closes[-1] > closes[-1 - lb]) for lb in TREND_LOOKBACKS}

    last_close = float(daily["close"].iloc[-1])
    stop_move = stop_sd * sd1
    z80 = stats.norm.ppf(0.9)
    out = {
        "schema_version": 1,
        "symbol": symbol,
        "source": source,
        "as_of_day": str(daily.index[-1].date()),
        "forecast_for_day": str((daily.index[-1] + pd.Timedelta(days=1)).date()),
        "last_close": last_close,
        "model": model,
        "next_day_vol_pct": sd1 * 100,
        "next_day_ann_vol": ann1,
        "next_7d_ann_vol": float(annualize(forecasts[7][model])),
        "vol_percentile_vs_history": percentile,
        "regime": "high" if percentile >= 80 else ("low" if percentile <= 20 else "normal"),
        "range_80": [last_close * math.exp(-z80 * sd1), last_close * math.exp(z80 * sd1)],
        "target_ann_vol": target_vol,
        "vol_target_weight": weight,
        "trend": {"score": score, "votes": votes},
        "trend_vol_weight": score * weight,
        "cap": cap,
        "stop": {
            "sd_multiple": stop_sd,
            "distance_pct": (math.exp(stop_move) - 1) * 100,
            "long_stop": last_close * math.exp(-stop_move),
            "short_stop": last_close * math.exp(stop_move),
        },
        "all_models_ann_vol": {
            f"h{h}": {name: (float(annualize(value)) if np.isfinite(value) else None) for name, value in values.items()}
            for h, values in forecasts.items()
        },
        "disclaimer": "Not investment advice. This sizes risk; it says nothing about direction.",
    }
    if equity is not None and risk_pct is not None:
        loss_per_unit = last_close * (1 - math.exp(-stop_move))
        units_by_risk = equity * risk_pct / 100 / loss_per_unit
        units_by_weight = equity * weight / last_close
        units = min(units_by_risk, units_by_weight)
        out["size"] = {
            "equity": equity,
            "risk_pct": risk_pct,
            "units": units,
            "notional": units * last_close,
            "binding": "risk" if units_by_risk <= units_by_weight else "vol_target",
            "loss_at_stop": units * loss_per_unit,
        }
    return out
