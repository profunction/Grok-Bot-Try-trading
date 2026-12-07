"""TimesFM 3.0. Weights are non-commercial; this study is a research comparison.

TimesFM 2.5 is not kept. The PyPI 3.0.2 wheel does not ship the ``timesfm3``
package, so the install is the GitHub tree that does. Past-only covariates
are volume and funding. Symmetric averaging is off so the CPU grid finishes.
"""

from __future__ import annotations

import numpy as np

from kronos_analysis.forecasting.base import CloseForecast, Forecaster, closes_of, past_covariates

_MODELS: dict[str, object] = {}


def _model(device: str):
    if device in _MODELS:
        return _MODELS[device]
    from timesfm3 import ModelConfig, TimesFM3Forecaster

    mapped = "cuda" if device.startswith("cuda") else "cpu"
    loaded = TimesFM3Forecaster(
        ModelConfig(
            checkpoint_path="google/timesfm-3.0-pytorch",
            per_core_batch_size=8,
            device=mapped,
        )
    )
    _MODELS[device] = loaded
    return loaded


class TimesFM3Model(Forecaster):
    def __init__(self, device: str, use_covariates: bool, batch_size: int = 8):
        self.name = "timesfm-3-cov" if use_covariates else "timesfm-3"
        self.use_covariates = use_covariates
        self.batch_size = batch_size
        self.model = _model(device)

    def forecast_batch(self, histories, pred_len, future_timestamps):
        del future_timestamps
        contexts = [closes_of(frame).astype(np.float32) for frame in histories]
        covariates = None
        if self.use_covariates:
            covariates = [
                np.stack(list(past_covariates(frame).values())).astype(np.float32) for frame in histories
            ]
        outputs = list(
            self.model.predict_batch(
                contexts,
                horizon=pred_len,
                past_only_covariates=covariates,
                return_quantiles=False,
                use_symmetric_averaging=False,
                make_positive=True,
            )
        )
        forecasts = []
        for output in outputs:
            point = np.asarray(output.forecast, dtype=float).reshape(-1)
            forecasts.append(CloseForecast(self.name, point[:pred_len]))
        if len(forecasts) != len(histories):
            raise RuntimeError(f"TimesFM 3 returned {len(forecasts)} forecasts for {len(histories)} windows")
        return forecasts

    def close(self) -> None:
        return None
