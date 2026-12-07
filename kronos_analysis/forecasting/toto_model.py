"""Datadog Toto 2.0 4M, the small CPU checkpoint.

The public ``forecast`` API takes target variates, not a separate past-only
covariate channel, so there is no volume/funding variant here.
"""

from __future__ import annotations

import numpy as np
import torch

from kronos_analysis.forecasting.base import CloseForecast, Forecaster, closes_of

_MODELS: dict[str, object] = {}


def _model(device: str):
    if device in _MODELS:
        return _MODELS[device]
    from toto2 import Toto2Model

    mapped = "cuda" if device.startswith("cuda") else ("mps" if device == "mps" else "cpu")
    loaded = Toto2Model.from_pretrained("Datadog/Toto-2.0-4m").to(mapped).eval()
    _MODELS[device] = loaded
    return loaded


class TotoForecaster(Forecaster):
    def __init__(self, device: str, batch_size: int = 16):
        self.name = "toto-4m"
        self.batch_size = batch_size
        self.model = _model(device)
        self.device = "cuda" if device.startswith("cuda") else ("mps" if device == "mps" else "cpu")

    def forecast_batch(self, histories, pred_len, future_timestamps):
        del future_timestamps
        device = torch.device(self.device)
        forecasts = []
        # The 4M model is cheap; one series per call keeps the mask shapes obvious.
        for frame in histories:
            close = closes_of(frame).astype(np.float32)
            target = torch.tensor(close, device=device).view(1, 1, -1)
            quantiles = self.model.forecast(
                {
                    "target": target,
                    "target_mask": torch.ones_like(target, dtype=torch.bool),
                    "series_ids": torch.zeros(1, 1, dtype=torch.long, device=device),
                },
                horizon=pred_len,
                decode_block_size=768,
                has_missing_values=False,
            )
            array = quantiles.detach().float().cpu().numpy()
            # (9, batch, n_variates, horizon), median is index 4.
            point = np.asarray(array[4, 0, 0, :pred_len], dtype=float)
            forecasts.append(CloseForecast(self.name, point))
        return forecasts

    def close(self) -> None:
        return None
