"""NX-AI TiRex-2. Past covariates are volume and funding; nothing is treated as known in the future."""

from __future__ import annotations

import numpy as np
import torch

from kronos_analysis.forecasting.base import CloseForecast, Forecaster, closes_of, past_covariates

_MODELS: dict[str, object] = {}


def _model(device: str):
    if device in _MODELS:
        return _MODELS[device]
    from tirex2 import load_model

    mapped = "cuda" if device.startswith("cuda") else device
    loaded = load_model("NX-AI/TiRex-2", device=mapped, compile=False)
    _MODELS[device] = loaded
    return loaded


class TiRexForecaster(Forecaster):
    def __init__(self, device: str, use_covariates: bool, batch_size: int = 16):
        self.name = "tirex-2-cov" if use_covariates else "tirex-2"
        self.use_covariates = use_covariates
        self.batch_size = batch_size
        self.model = _model(device)

    def forecast_batch(self, histories, pred_len, future_timestamps):
        from tirex2 import TimeseriesType

        del future_timestamps
        series = []
        for frame in histories:
            target = torch.tensor(closes_of(frame), dtype=torch.float32).unsqueeze(0)
            past = None
            if self.use_covariates:
                columns = past_covariates(frame)
                past = torch.tensor(np.stack(list(columns.values())), dtype=torch.float32)
            series.append(TimeseriesType(target=target, past_covariates=past, future_covariates=None))
        raw = self.model.forecast(series, prediction_length=pred_len, output_type="numpy")
        forecasts = []
        for item in raw:
            array = np.asarray(item, dtype=float)
            # (n_targets, 9 quantiles from 0.1 to 0.9, prediction_length)
            if array.ndim != 3:
                raise RuntimeError(f"unexpected TiRex forecast shape {array.shape}")
            forecasts.append(CloseForecast(self.name, array[0, 4]))
        return forecasts

    def close(self) -> None:
        return None
