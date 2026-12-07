"""Model names and constructors. Heavy imports happen inside each loader."""

from __future__ import annotations

from kronos_analysis.forecasting.base import Forecaster

MODEL_NAMES = (
    "kronos-small",
    "kronos-base",
    "chronos-bolt-small",
    "chronos-bolt-base",
    "timesfm",
    "moirai",
    "flat",
    "momentum",
    "meanrev",
    "ets",
)

ALIASES = {
    "kronos": "kronos-small",
    "chronos": "chronos-bolt-small",
    "chronos-bolt": "chronos-bolt-small",
}

# Flat is the baseline the other forecasts are scored against, not an ensemble member.
ENSEMBLE_EXCLUDED = frozenset({"flat"})

MOIRAI_SKIP_REASON = (
    "uni2ts (Moirai) was not installed. The current release requires torch<2.5 and "
    "pulls a CUDA wheel, which would replace the CPU PyTorch this project uses and "
    "break Chronos-Bolt (it needs torch>=2.7). No Moirai numbers were produced."
)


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
    if name in {"flat", "momentum", "meanrev", "ets"}:
        from kronos_analysis.forecasting.classical import ClassicalForecaster

        return ClassicalForecaster(name)
    if name in {"kronos-small", "kronos-base", "kronos-mini"}:
        from kronos_analysis.forecasting.kronos_model import KronosForecaster

        size = name.split("-", 1)[1]
        return KronosForecaster(
            size,
            device,
            sample_count=int(options.get("kronos_samples", 1)),
            temperature=float(options.get("temperature", 1.0)),
            top_p=float(options.get("top_p", 0.9)),
            top_k=int(options.get("top_k", 0)),
            seed=int(options.get("seed", 42)),
            batch_size=int(options.get("kronos_batch_size", 4)),
        )
    if name in {"chronos-bolt-small", "chronos-bolt-base"}:
        from kronos_analysis.forecasting.chronos_model import ChronosBoltForecaster

        size = "small" if name.endswith("small") else "base"
        return ChronosBoltForecaster(
            f"amazon/chronos-bolt-{size}",
            name,
            device,
            batch_size=int(options.get("chronos_batch_size", 32)),
        )
    if name == "timesfm":
        from kronos_analysis.forecasting.timesfm_model import TimesFMForecaster

        return TimesFMForecaster(
            device,
            max_context=int(options.get("timesfm_context", 512)),
            max_horizon=int(options.get("timesfm_horizon", 64)),
            batch_size=int(options.get("timesfm_batch_size", 8)),
        )
    if name == "moirai":
        try:
            import uni2ts  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(MOIRAI_SKIP_REASON) from exc
        raise RuntimeError(
            "uni2ts imported, but this project does not ship a Moirai runner because "
            "the supported uni2ts release conflicts with the CPU torch/Chronos stack."
        )
    raise ValueError(f"unknown model {name}")
