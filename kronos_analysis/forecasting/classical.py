"""Cheap baselines that do not download weights.

``flat`` is last-close persistence. ``momentum`` repeats the recent average
return. ``meanrev`` walks from the last close toward a trailing mean.
``ets`` is Holt's linear exponential smoothing, refit on each context window
only (the future of that window is not in the fit).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from kronos_analysis.forecasting.base import CloseForecast, Forecaster, closes_of, last_close_of


def momentum_path(close: np.ndarray, pred_len: int, look: int = 24) -> np.ndarray:
    if len(close) < 2:
        return np.full(pred_len, float(close[-1]))
    returns = np.diff(close) / np.clip(close[:-1], 1e-12, None)
    window = min(look, len(returns))
    drift = float(np.mean(returns[-window:])) if window else 0.0
    drift = float(np.clip(drift, -0.2, 0.2))
    level = float(close[-1])
    path = np.empty(pred_len, dtype=float)
    for i in range(pred_len):
        level = level * (1.0 + drift)
        path[i] = level
    return path


def mean_reversion_path(close: np.ndarray, pred_len: int, look: int = 48) -> np.ndarray:
    window = min(look, len(close))
    anchor = float(np.mean(close[-window:]))
    last = float(close[-1])
    fractions = np.linspace(1.0 / pred_len, 1.0, pred_len)
    return last + (anchor - last) * fractions


def flat_path(close: np.ndarray, pred_len: int) -> np.ndarray:
    return np.full(pred_len, float(close[-1]), dtype=float)


def ets_path(close: np.ndarray, pred_len: int) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    series = pd.Series(np.asarray(close, dtype=float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = ExponentialSmoothing(
            series,
            trend="add",
            seasonal=None,
            initialization_method="estimated",
        ).fit(optimized=True, use_brute=False)
        forecast = np.asarray(fitted.forecast(pred_len), dtype=float)
    if not np.isfinite(forecast).all():
        raise RuntimeError("ETS forecast was non-finite")
    last = float(close[-1])
    # Additive trend can run away on a short noisy window. Keep the path in a
    # wide price band so one explosion does not dominate MAPE by itself.
    lower = max(last * 0.05, 1e-8)
    upper = last * 20.0
    return np.clip(forecast, lower, upper)


class ClassicalForecaster(Forecaster):
    def __init__(self, name: str):
        if name not in {"flat", "momentum", "meanrev", "ets"}:
            raise ValueError(f"unknown classical model {name}")
        self.name = name
        self.batch_size = 10_000

    def forecast_batch(self, histories, pred_len, future_timestamps):
        del future_timestamps
        forecasts = []
        for frame in histories:
            close = closes_of(frame)
            last_close_of(frame)
            if self.name == "flat":
                path = flat_path(close, pred_len)
            elif self.name == "momentum":
                path = momentum_path(close, pred_len)
            elif self.name == "meanrev":
                path = mean_reversion_path(close, pred_len)
            else:
                path = ets_path(close, pred_len)
            forecasts.append(CloseForecast(self.name, path))
        return forecasts
