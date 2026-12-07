"""t0-gamma from The Forecasting Company.

Past covariates are extra context variates (volume, funding). They are not
known over the horizon, so they are not passed as ``future_covariates``.
"""

from __future__ import annotations

import numpy as np
import torch

from kronos_analysis.forecasting.base import CloseForecast, Forecaster, closes_of, past_covariates

_MODELS: dict[str, object] = {}


def _model(device: str):
    if device in _MODELS:
        return _MODELS[device]
    from t0 import T0Forecaster

    loaded = T0Forecaster.from_pretrained("theforecastingcompany/t0-gamma").eval()
    mapped = "cuda" if device.startswith("cuda") else ("mps" if device == "mps" else "cpu")
    loaded = loaded.to(mapped)
    _MODELS[device] = loaded
    return loaded


class T0ForecasterModel(Forecaster):
    def __init__(self, device: str, use_covariates: bool, batch_size: int = 16):
        self.name = "t0-gamma-cov" if use_covariates else "t0-gamma"
        self.use_covariates = use_covariates
        self.batch_size = batch_size
        self.model = _model(device)

    def forecast_batch(self, histories, pred_len, future_timestamps):
        del future_timestamps
        if self.use_covariates:
            rows = []
            for frame in histories:
                columns = [closes_of(frame)]
                columns.extend(past_covariates(frame).values())
                rows.append(np.stack(columns))
            context = np.stack(rows).astype(np.float32)
        else:
            context = np.stack([closes_of(frame) for frame in histories]).astype(np.float32)
        output = self.model.predict(context, horizon=pred_len, quantile_levels=[0.1, 0.5, 0.9])
        median = np.asarray(output.median, dtype=float)
        if median.ndim == 3:
            median = median[:, 0, :]
        if median.shape != (len(histories), pred_len):
            raise RuntimeError(f"unexpected t0 median shape {median.shape}")
        return [CloseForecast(self.name, median[index]) for index in range(len(histories))]

    def close(self) -> None:
        return None
