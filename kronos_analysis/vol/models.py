"""Walk-forward daily variance forecasters.

Each function returns an array ``f`` aligned with the daily frame: ``f[i]`` is the
forecast, made at the end of day ``i``, of the average daily variance over days
``i + 1 ... i + h``. It only reads data from days ``<= i``. Regression models are
fitted on pairs whose target window ends by day ``i`` (row ``j`` with ``j + h <= i``).

Models (all fixed before the study ran):

- ``naive``: yesterday's RV.
- ``roll30``: mean RV over the last 30 days. This is the "rolling volatility" range
  the earlier stack study found better calibrated than the stack.
- ``ewma``: RiskMetrics, lambda 0.94, on squared daily close-to-close returns.
- ``garch``: GARCH(1,1), Gaussian QMLE on daily returns, refit every 30 days.
- ``har``: Corsi HAR-RV in logs, daily / 7-day / 30-day components, refit daily.
- ``shar``: HAR with the daily RV split into down and up semivariance (Patton and
  Sheppard), which lets a down day raise the forecast more than an up day.
- ``combo``: plain mean of ``har``, ``shar`` and ``garch``.
- ``har_gk``: ``har`` plus the day's Garman-Klass range variance from the 1h bars.
- ``har_full``: ``har_gk`` plus down semivariance and the size of a down day
  (the leverage effect). Added in the second round, with the extended history.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

FLOOR = 1e-10
WEEK = 7
MONTH = 30
EWMA_LAMBDA = 0.94
GARCH_REFIT = 30
MIN_TRAIN = 120

MODEL_NAMES = ("naive", "roll30", "ewma", "garch", "har", "shar", "combo", "har_gk", "har_full")


def target_variance(rv: np.ndarray, h: int) -> np.ndarray:
    """``y[i]`` = mean of ``rv[i + 1 : i + 1 + h]``, NaN where the window runs off the end or hits a gap."""
    rv = np.asarray(rv, dtype=float)
    n = len(rv)
    out = np.full(n, np.nan)
    for i in range(n - h):
        window = rv[i + 1 : i + 1 + h]
        if not np.isnan(window).any():
            out[i] = window.mean()
    return out


def _trailing_mean(values: np.ndarray, length: int) -> np.ndarray:
    series = pd.Series(values)
    return series.rolling(length, min_periods=int(length * 0.8)).mean().to_numpy()


def naive(daily: pd.DataFrame, h: int) -> np.ndarray:
    del h
    return daily["rv"].to_numpy(dtype=float).copy()


def roll30(daily: pd.DataFrame, h: int) -> np.ndarray:
    del h
    return _trailing_mean(daily["rv"].to_numpy(dtype=float), MONTH)


def _ewma_filter(sq: np.ndarray, lam: float) -> np.ndarray:
    """``s[i]`` = lam * s[i-1] + (1-lam) * sq[i]; gaps carry the last value."""
    out = np.full(len(sq), np.nan)
    state = np.nan
    for i, value in enumerate(sq):
        if np.isnan(value):
            out[i] = state
            continue
        state = value if np.isnan(state) else lam * state + (1 - lam) * value
        out[i] = state
    return out


def ewma(daily: pd.DataFrame, h: int) -> np.ndarray:
    del h
    sq = daily["ret"].to_numpy(dtype=float) ** 2
    out = _ewma_filter(sq, EWMA_LAMBDA)
    out[: MONTH - 1] = np.nan
    return out


# ---------------------------------------------------------------- GARCH(1,1)


def _garch_variance(r2: np.ndarray, omega: float, alpha: float, beta: float, start: float) -> np.ndarray:
    """Conditional variance for each return, ``sig2[t]`` uses ``r2[: t]`` only.

    ``sig2[t] = omega + alpha r2[t-1] + beta sig2[t-1]``. Returned length is
    ``len(r2) + 1``: the last element is the one-step-ahead forecast.
    """
    driven = np.concatenate([[start], omega + alpha * r2])
    # y[t] = driven[t] + beta y[t-1], y[0] = start.
    out = lfilter([1.0], [1.0, -beta], driven[1:], zi=[beta * start])[0]
    return np.concatenate([[start], out])


def _garch_nll(params: np.ndarray, r2: np.ndarray, start: float) -> float:
    omega, alpha, beta = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
        return 1e12
    sig2 = _garch_variance(r2, omega, alpha, beta, start)[:-1]
    sig2 = np.maximum(sig2, FLOOR)
    return float(0.5 * np.sum(np.log(sig2) + r2 / sig2))


def fit_garch(returns: np.ndarray, warm: np.ndarray | None = None) -> np.ndarray:
    r = returns[~np.isnan(returns)]
    r2 = r**2
    var = float(np.mean(r2))
    start = float(np.mean(r2[:MONTH]))
    x0 = warm if warm is not None else np.array([var * 0.05, 0.08, 0.87])
    result = minimize(
        _garch_nll,
        x0,
        args=(r2, start),
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-8, "maxiter": 2000},
    )
    return result.x if result.fun < 1e11 else x0


def _garch_horizon(next_var: float, params: np.ndarray, h: int) -> float:
    omega, alpha, beta = params
    persistence = alpha + beta
    long_run = omega / (1 - persistence)
    steps = persistence ** np.arange(h)
    return float(np.mean(long_run + steps * (next_var - long_run)))


def garch(daily: pd.DataFrame, h: int, start: int = MIN_TRAIN) -> np.ndarray:
    returns = daily["ret"].to_numpy(dtype=float)
    n = len(returns)
    out = np.full(n, np.nan)
    params = None
    fitted_at = -GARCH_REFIT
    for i in range(start, n):
        if i - fitted_at >= GARCH_REFIT or params is None:
            params = fit_garch(returns[1 : i + 1], params)
            fitted_at = i
        r2 = returns[1 : i + 1] ** 2
        # A gap day has no return. Use the sample mean so the recursion keeps going.
        r2[np.isnan(r2)] = np.nanmean(r2)
        start_var = float(np.mean(r2[:MONTH]))
        path = _garch_variance(r2, *params, start=start_var)
        out[i] = _garch_horizon(float(path[-1]), params, h)
    return out


# ---------------------------------------------------------------- HAR family


def har_features(daily: pd.DataFrame, semi: bool = False, variant: str = "plain") -> np.ndarray:
    rv = daily["rv"].to_numpy(dtype=float)
    week = _trailing_mean(rv, WEEK)
    month = _trailing_mean(rv, MONTH)
    if semi:
        cols = [daily["rs_neg"].to_numpy(dtype=float), daily["rs_pos"].to_numpy(dtype=float), week, month]
    else:
        cols = [rv, week, month]
    if variant in ("gk", "full"):
        cols.append(daily["gk"].to_numpy(dtype=float))
    if variant == "full":
        cols.append(daily["rs_neg"].to_numpy(dtype=float))
    logs = [np.log(np.maximum(col, FLOOR)) for col in cols]
    extra = []
    if variant == "full":
        ret = daily["ret"].to_numpy(dtype=float)
        # A NaN return (gap day) makes the row unusable, as it should.
        extra.append(np.where(ret < 0, -ret, np.where(np.isnan(ret), np.nan, 0.0)))
    return np.column_stack([np.ones(len(rv))] + logs + extra)


def _har(daily: pd.DataFrame, h: int, semi: bool, start: int = MIN_TRAIN, variant: str = "plain") -> np.ndarray:
    x = har_features(daily, semi, variant)
    y_level = target_variance(daily["rv"].to_numpy(dtype=float), h)
    y = np.log(np.maximum(y_level, FLOOR))
    y[np.isnan(y_level)] = np.nan
    usable = ~np.isnan(x).any(axis=1) & ~np.isnan(y)
    n = len(y)
    out = np.full(n, np.nan)
    for i in range(start, n):
        if np.isnan(x[i]).any():
            continue
        # Row j's target ends on day j + h, which must be <= i.
        train = usable.copy()
        train[i - h + 1 :] = False
        if train.sum() < MIN_TRAIN // 2:
            continue
        coef, *_ = np.linalg.lstsq(x[train], y[train], rcond=None)
        resid = y[train] - x[train] @ coef
        # Log-normal bias correction so the forecast is of the variance, not its median.
        out[i] = float(np.exp(x[i] @ coef + 0.5 * np.var(resid)))
    return out


def har(daily: pd.DataFrame, h: int) -> np.ndarray:
    return _har(daily, h, semi=False)


def shar(daily: pd.DataFrame, h: int) -> np.ndarray:
    return _har(daily, h, semi=True)


def har_gk(daily: pd.DataFrame, h: int) -> np.ndarray:
    return _har(daily, h, semi=False, variant="gk")


def har_full(daily: pd.DataFrame, h: int) -> np.ndarray:
    return _har(daily, h, semi=False, variant="full")


def all_forecasts(daily: pd.DataFrame, h: int) -> dict[str, np.ndarray]:
    out = {
        "naive": naive(daily, h),
        "roll30": roll30(daily, h),
        "ewma": ewma(daily, h),
        "garch": garch(daily, h),
        "har": har(daily, h),
        "shar": shar(daily, h),
    }
    out["combo"] = np.mean(np.vstack([out["har"], out["shar"], out["garch"]]), axis=0)
    out["har_gk"] = har_gk(daily, h)
    out["har_full"] = har_full(daily, h)
    return out
