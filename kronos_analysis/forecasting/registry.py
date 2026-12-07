"""Model names and constructors. Heavy imports happen inside each loader."""

from __future__ import annotations

from kronos_analysis.forecasting.base import Forecaster

MODEL_NAMES = (
    "kronos-small",
    "flat",
    "momentum",
    "ets",
    "chronos-2",
    "chronos-2-cov",
    "tirex-2",
    "tirex-2-cov",
    "t0-gamma",
    "t0-gamma-cov",
    "timestral-28m",
    "timestral-28m-cov",
    "timesfm-3",
    "timesfm-3-cov",
    "toto-4m",
)

ALIASES = {
    "kronos": "kronos-small",
    "chronos": "chronos-2",
    "tirex": "tirex-2",
    "t0": "t0-gamma",
    "timestral": "timestral-28m",
    "timesfm": "timesfm-3",
    "toto": "toto-4m",
}

# Flat is the baseline the other forecasts are scored against, not an ensemble member.
ENSEMBLE_EXCLUDED = frozenset({"flat"})


def expand_model_names(requested: list[str] | None) -> list[str]:
    if not requested or requested == ["all"]:
        return list(MODEL_NAMES)
    names = []
    for item in requested:
        key = ALIASES.get(item, item)
        if key not in MODEL_NAMES:
            known = ", ".join(MODEL_NAMES)
            raise ValueError(f"unknown model {item!r}. Choose from: {known}, or all")
        if key not in names:
            names.append(key)
    return names


def load_forecaster(name: str, device: str, **options) -> Forecaster:
    """Construct one model. Raises if it cannot be loaded; callers record the skip."""
    if name in {"flat", "momentum", "ets"}:
        from kronos_analysis.forecasting.classical import ClassicalForecaster

        return ClassicalForecaster(name)
    if name == "kronos-small":
        from kronos_analysis.forecasting.kronos_model import KronosForecaster

        return KronosForecaster(
            "small",
            device,
            sample_count=int(options.get("kronos_samples", 1)),
            temperature=float(options.get("temperature", 1.0)),
            top_p=float(options.get("top_p", 0.9)),
            top_k=int(options.get("top_k", 0)),
            seed=int(options.get("seed", 42)),
            batch_size=int(options.get("kronos_batch_size", 4)),
        )
    if name in {"chronos-2", "chronos-2-cov"}:
        from kronos_analysis.forecasting.chronos_model import Chronos2Forecaster

        return Chronos2Forecaster(
            device,
            use_covariates=name.endswith("-cov"),
            batch_size=int(options.get("chronos_batch_size", 32)),
        )
    if name in {"tirex-2", "tirex-2-cov"}:
        from kronos_analysis.forecasting.tirex_model import TiRexForecaster

        return TiRexForecaster(device, use_covariates=name.endswith("-cov"))
    if name in {"t0-gamma", "t0-gamma-cov"}:
        from kronos_analysis.forecasting.t0_model import T0ForecasterModel

        return T0ForecasterModel(device, use_covariates=name.endswith("-cov"))
    if name in {"timestral-28m", "timestral-28m-cov"}:
        from kronos_analysis.forecasting.timestral_model import TimestralForecasterModel

        return TimestralForecasterModel(device, use_covariates=name.endswith("-cov"))
    if name in {"timesfm-3", "timesfm-3-cov"}:
        from kronos_analysis.forecasting.timesfm_model import TimesFM3Model

        return TimesFM3Model(device, use_covariates=name.endswith("-cov"))
    if name == "toto-4m":
        from kronos_analysis.forecasting.toto_model import TotoForecaster

        return TotoForecaster(device)
    raise ValueError(f"unknown model {name}")
