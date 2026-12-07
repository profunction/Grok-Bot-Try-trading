"""Mistral Timestral-28M. The 123M and 209M checkpoints also run on CPU; 28M is the size used here.

Past covariates are volume and funding. Symmetric averaging stays on because
that is the released inference default and the model is small.
"""

from __future__ import annotations

import numpy as np

from kronos_analysis.forecasting.base import CloseForecast, Forecaster, closes_of, past_covariates

_MODELS: dict[str, object] = {}
REPO = "mistralai/Timestral-28M"


def _model(device: str):
    if device in _MODELS:
        return _MODELS[device]
    from timestral import TimestralForecaster

    mapped = "cuda" if device.startswith("cuda") else ("mps" if device == "mps" else "cpu")
    loaded = TimestralForecaster.from_pretrained(REPO, device=mapped)
    _MODELS[device] = loaded
    return loaded


class TimestralForecasterModel(Forecaster):
    def __init__(self, device: str, use_covariates: bool, batch_size: int = 16):
        self.name = "timestral-28m-cov" if use_covariates else "timestral-28m"
        self.use_covariates = use_covariates
        self.batch_size = batch_size
        self.model = _model(device)

    def forecast_batch(self, histories, pred_len, future_timestamps):
        del future_timestamps
        context = np.stack([closes_of(frame) for frame in histories]).astype(np.float32)
        past = None
        if self.use_covariates:
            rows = [np.stack(list(past_covariates(frame).values())) for frame in histories]
            past = np.stack(rows).astype(np.float32)
        forecast = self.model.forecast(
            context,
            prediction_length=pred_len,
            past_covariates=past,
            symmetric_averaging=True,
            clip_nonnegative=True,
        )
        median = np.asarray(forecast.median, dtype=float)
        if median.ndim == 3:
            median = median[:, 0, :]
        if median.shape != (len(histories), pred_len):
            raise RuntimeError(f"unexpected Timestral median shape {median.shape}")
        return [CloseForecast(self.name, median[index]) for index in range(len(histories))]

    def close(self) -> None:
        return None
