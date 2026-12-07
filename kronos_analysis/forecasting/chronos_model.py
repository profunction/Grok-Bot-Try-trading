"""Amazon Chronos-Bolt. Quantile forecasts; the point path is the 0.5 quantile."""

from __future__ import annotations

import gc

import numpy as np
import torch

from kronos_analysis.forecasting.base import CloseForecast, Forecaster, closes_of


class ChronosBoltForecaster(Forecaster):
    def __init__(self, model_id: str, name: str, device: str, batch_size: int = 32):
        from chronos import BaseChronosPipeline

        self.name = name
        self.model_id = model_id
        self.batch_size = batch_size
        if device.startswith("cuda"):
            mapped = "cuda"
            dtype = torch.bfloat16
        elif device == "mps":
            mapped = "mps"
            dtype = torch.float32
        else:
            mapped = "cpu"
            dtype = torch.float32
        self.pipeline = BaseChronosPipeline.from_pretrained(
            model_id,
            device_map=mapped,
            torch_dtype=dtype,
        )

    def forecast_batch(self, histories, pred_len, future_timestamps):
        del future_timestamps
        context = [torch.tensor(closes_of(frame), dtype=torch.float32) for frame in histories]
        quantiles, _mean = self.pipeline.predict_quantiles(
            context,
            prediction_length=pred_len,
            quantile_levels=[0.1, 0.5, 0.9],
        )
        array = quantiles.detach().float().cpu().numpy()
        # (batch, pred_len, quantiles) after predict_quantiles.
        if array.ndim != 3 or array.shape[-1] != 3:
            raise RuntimeError(f"unexpected Chronos quantile shape {array.shape}")
        forecasts = []
        for row in array:
            point = np.asarray(row[:, 1], dtype=float)
            forecasts.append(
                CloseForecast(
                    self.name,
                    point,
                    lower=np.asarray(row[:, 0], dtype=float),
                    upper=np.asarray(row[:, 2], dtype=float),
                )
            )
        return forecasts

    def close(self) -> None:
        pipeline = getattr(self, "pipeline", None)
        if pipeline is not None:
            del self.pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
