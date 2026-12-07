"""Google TimesFM 2.5 (200M), the CPU-sized checkpoint.

TimesFM 2.0 500M wants about 16 GB of RAM. The TimesFM 3 class is a separate
package that this install does not ship. 2.5 is the model that actually loads.
``torch.compile`` stays off: on CPU the compile step is slower than the forecast.
"""

from __future__ import annotations

import gc

import numpy as np
import torch

from kronos_analysis.forecasting.base import CloseForecast, Forecaster, closes_of


class TimesFMForecaster(Forecaster):
    def __init__(self, device: str, max_context: int = 512, max_horizon: int = 64, batch_size: int = 8):
        import timesfm

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("TimesFM was asked for CUDA but CUDA is not available")
        self.name = "timesfm"
        self.batch_size = batch_size
        self.max_horizon = max_horizon
        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            "google/timesfm-2.5-200m-pytorch",
            torch_compile=False,
        )
        self.model.compile(
            timesfm.ForecastConfig(
                max_context=max_context,
                max_horizon=max_horizon,
                normalize_inputs=True,
                per_core_batch_size=batch_size,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )

    def forecast_batch(self, histories, pred_len, future_timestamps):
        del future_timestamps
        if pred_len > self.max_horizon:
            raise ValueError(f"TimesFM was compiled for horizon {self.max_horizon}, got {pred_len}")
        inputs = [np.asarray(closes_of(frame), dtype=np.float32) for frame in histories]
        point, quantiles = self.model.forecast(horizon=pred_len, inputs=inputs)
        point = np.asarray(point, dtype=float)
        quantiles = np.asarray(quantiles, dtype=float)
        if point.shape[0] != len(histories) or point.shape[1] < pred_len:
            raise RuntimeError(f"unexpected TimesFM point shape {point.shape}")
        forecasts = []
        for index in range(len(histories)):
            lower = upper = None
            # Quantiles are typically (batch, horizon, levels). Use the ends when present.
            if quantiles.ndim == 3 and quantiles.shape[0] == len(histories):
                lower = quantiles[index, :pred_len, 0]
                upper = quantiles[index, :pred_len, -1]
            forecasts.append(
                CloseForecast(
                    self.name,
                    point[index, :pred_len],
                    lower=None if lower is None else np.asarray(lower, dtype=float),
                    upper=None if upper is None else np.asarray(upper, dtype=float),
                )
            )
        return forecasts

    def close(self) -> None:
        model = getattr(self, "model", None)
        if model is not None:
            del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
