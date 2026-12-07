"""Shared forecast type. Models return a close path, not a trading instruction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CloseForecast:
    name: str
    close: np.ndarray
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.close = np.asarray(self.close, dtype=float)
        if self.close.ndim != 1 or self.close.size == 0:
            raise ValueError(f"{self.name} forecast must be a non-empty 1-d close path")
        if not np.isfinite(self.close).all():
            raise ValueError(f"{self.name} forecast contains non-finite closes")


class Forecaster:
    """One model. ``forecast_batch`` may ignore timestamps when the model is univariate."""

    name: str
    batch_size: int = 32

    def forecast_batch(
        self,
        histories: list[pd.DataFrame],
        pred_len: int,
        future_timestamps: list[pd.Series],
    ) -> list[CloseForecast]:
        raise NotImplementedError

    def forecast_all(
        self,
        histories: list[pd.DataFrame],
        pred_len: int,
        future_timestamps: list[pd.Series],
    ) -> list[CloseForecast]:
        forecasts: list[CloseForecast] = []
        total = len(histories)
        step = max(1, int(self.batch_size))
        for start in range(0, total, step):
            stop = min(total, start + step)
            forecasts.extend(
                self.forecast_batch(
                    histories[start:stop],
                    pred_len,
                    future_timestamps[start:stop],
                )
            )
            print(f"  {self.name}: {stop}/{total}", flush=True)
        if len(forecasts) != total:
            raise RuntimeError(f"{self.name} returned {len(forecasts)} forecasts for {total} windows")
        return forecasts

    def close(self) -> None:
        return None


def closes_of(frame: pd.DataFrame) -> np.ndarray:
    return frame["close"].to_numpy(dtype=float)


def last_close_of(frame: pd.DataFrame) -> float:
    value = float(frame["close"].iloc[-1])
    if not np.isfinite(value) or value == 0.0:
        raise ValueError("context close must be finite and non-zero")
    return value


def past_covariates(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Volume, plus funding when the candle frame has a forward-filled rate.

    Both stop at the last closed bar. They are not treated as known over the
    forecast horizon.
    """
    covariates = {"volume": frame["volume"].to_numpy(dtype=np.float64)}
    if "funding_rate" in frame.columns:
        rate = frame["funding_rate"].to_numpy(dtype=float)
        if np.isfinite(rate).any():
            covariates["funding_rate"] = np.nan_to_num(rate, nan=0.0)
    return covariates
