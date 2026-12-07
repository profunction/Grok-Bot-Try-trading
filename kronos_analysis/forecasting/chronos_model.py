"""Amazon Chronos-2. Past-only covariates are volume and, when present, funding.

Chronos-Bolt is not kept. Chronos-2 is the current covariate-capable release
in this package. Point forecasts use the 0.5 quantile.
"""

from __future__ import annotations

import numpy as np
import torch

from kronos_analysis.forecasting.base import CloseForecast, Forecaster, closes_of, past_covariates

_PIPELINES: dict[str, object] = {}


def _pipeline(device: str):
    if device in _PIPELINES:
        return _PIPELINES[device]
    from chronos import Chronos2Pipeline

    if device.startswith("cuda"):
        mapped, dtype = "cuda", torch.bfloat16
    elif device == "mps":
        mapped, dtype = "mps", torch.float32
    else:
        mapped, dtype = "cpu", torch.float32
    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=mapped, torch_dtype=dtype)
    _PIPELINES[device] = pipeline
    return pipeline


class Chronos2Forecaster(Forecaster):
    def __init__(self, device: str, use_covariates: bool, batch_size: int = 32):
        self.name = "chronos-2-cov" if use_covariates else "chronos-2"
        self.use_covariates = use_covariates
        self.batch_size = batch_size
        self.pipeline = _pipeline(device)
        levels = [float(level) for level in self.pipeline.quantiles]
        if 0.5 not in levels:
            raise RuntimeError(f"Chronos-2 quantiles have no 0.5 level: {levels}")
        self.median_index = levels.index(0.5)

    def forecast_batch(self, histories, pred_len, future_timestamps):
        del future_timestamps
        inputs = []
        for frame in histories:
            item = {"target": closes_of(frame).astype(np.float32)}
            if self.use_covariates:
                item["past_covariates"] = {
                    name: values.astype(np.float32) for name, values in past_covariates(frame).items()
                }
            inputs.append(item)
        predicted = self.pipeline.predict(inputs, prediction_length=pred_len, batch_size=self.batch_size)
        forecasts = []
        for tensor in predicted:
            array = tensor.detach().float().cpu().numpy()
            # (n_variates, n_quantiles, prediction_length); the target is variate 0.
            point = np.asarray(array[0, self.median_index], dtype=float)
            forecasts.append(CloseForecast(self.name, point))
        return forecasts

    def close(self) -> None:
        return None
