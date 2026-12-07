"""Daily realized measures built from intraday bars.

Day ``d`` is the UTC calendar day. Its bars open at 00:00 ... 23:00 for 1h data,
and the last one closes at 00:00 on ``d + 1``. Everything for day ``d`` is
therefore known at the start of ``d + 1``, which is when a forecast for
``d + 1`` is made and a position for ``d + 1`` is set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_BAR_SHARE = 0.8


def daily_realized(frame: pd.DataFrame, bars_per_day: int = 24) -> pd.DataFrame:
    """Return one row per UTC day with close, log return, RV, and semivariances.

    ``rv`` is the sum of squared intraday log returns, rescaled when a few bars are
    missing. Days with fewer than ``MIN_BAR_SHARE`` of the expected bars are dropped.
    The intraday return that crosses midnight belongs to the day of its closing bar.
    """
    if frame.empty:
        raise ValueError("no bars")
    has_range = {"open", "high", "low"}.issubset(frame.columns)
    columns = ["timestamps", "open", "high", "low", "close"] if has_range else ["timestamps", "close"]
    data = frame[columns].copy()
    data["timestamps"] = pd.to_datetime(data["timestamps"], utc=True)
    data = data.sort_values("timestamps").drop_duplicates("timestamps")
    data["ret"] = np.log(data["close"].astype(float)).diff()
    data = data.dropna(subset=["ret"])
    data["day"] = data["timestamps"].dt.floor("D")
    data["sq"] = data["ret"] ** 2
    data["neg"] = np.where(data["ret"] < 0, data["sq"], 0.0)
    data["pos"] = np.where(data["ret"] > 0, data["sq"], 0.0)
    if has_range:
        # Garman-Klass per bar: 0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2. Uses the
        # intrabar range, which is less noisy than one close-to-close return.
        hl = np.log(data["high"].astype(float) / data["low"].astype(float))
        co = np.log(data["close"].astype(float) / data["open"].astype(float))
        data["gk"] = (0.5 * hl**2 - (2 * np.log(2) - 1) * co**2).clip(lower=0)
    else:
        data["gk"] = data["sq"]

    grouped = data.groupby("day")
    out = pd.DataFrame(
        {
            "close": grouped["close"].last(),
            "n": grouped["ret"].size(),
            "rv": grouped["sq"].sum(),
            "rs_neg": grouped["neg"].sum(),
            "rs_pos": grouped["pos"].sum(),
            "gk": grouped["gk"].sum(),
        }
    )
    keep = out["n"] >= MIN_BAR_SHARE * bars_per_day
    scale = bars_per_day / out["n"].clip(lower=1)
    for column in ("rv", "rs_neg", "rs_pos", "gk"):
        out[column] = out[column] * scale
    out = out[keep]
    full = pd.date_range(out.index.min(), out.index.max(), freq="D", tz="UTC")
    out = out.reindex(full)
    # A gap day breaks the daily return chain. Leave it as NaN so nothing trades through it.
    out["ret"] = np.log(out["close"]).diff()
    out.index.name = "day"
    return out


def annualize(daily_variance, days: int = 365):
    return np.sqrt(np.asarray(daily_variance, dtype=float) * days)
