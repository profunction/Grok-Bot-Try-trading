"""Kronos-small and Kronos-base as close-path forecasters.

Point forecasts use ``KronosPredictor.predict_batch``. ``sample_count`` paths
are averaged inside Kronos, which is the upstream ``predict`` behavior.
The comparison run uses one sample so the autoregressive loop stays on CPU.
"""

from __future__ import annotations

import gc

import pandas as pd
import torch

from kronos_analysis.engine import load_predictor, set_seed
from kronos_analysis.forecasting.base import CloseForecast, Forecaster


class KronosForecaster(Forecaster):
    def __init__(
        self,
        size: str,
        device: str,
        sample_count: int = 1,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 0,
        seed: int = 42,
        batch_size: int = 4,
    ):
        if size != "small":
            raise ValueError("only Kronos-small is kept; Kronos-base lost to it on every series")
        self.name = f"kronos-{size}"
        self.sample_count = sample_count
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.batch_size = batch_size
        set_seed(seed)
        self.predictor, self.spec = load_predictor(size, device)

    def forecast_batch(self, histories, pred_len, future_timestamps):
        frames = []
        past = []
        future = []
        columns = ["open", "high", "low", "close", "volume", "amount"]
        for frame, stamps in zip(histories, future_timestamps):
            frames.append(frame.loc[:, columns].reset_index(drop=True))
            past.append(pd.Series(pd.to_datetime(frame["timestamps"], utc=True)).reset_index(drop=True))
            future.append(pd.Series(pd.to_datetime(stamps, utc=True)).reset_index(drop=True))
        predicted = self.predictor.predict_batch(
            frames,
            past,
            future,
            pred_len,
            T=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            sample_count=self.sample_count,
            verbose=False,
        )
        return [CloseForecast(self.name, item["close"].to_numpy(dtype=float)) for item in predicted]

    def close(self) -> None:
        predictor = getattr(self, "predictor", None)
        if predictor is not None:
            del self.predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
