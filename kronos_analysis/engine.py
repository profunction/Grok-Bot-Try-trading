"""Load Kronos and run a forecast or a walk-forward backtest."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kronos_analysis.plotting import plot_forecast
from kronos_analysis.report import build_backtest_payload, build_forecast_payload
from kronos_analysis.summary import evaluate_windows, forecast_from_paths
from kronos_analysis.timeframes import (
    clamp_lookback,
    future_timestamps,
    safe_symbol,
    walk_forward_slices,
)
from kronos_analysis.vendor_loader import load_kronos_modules

MODELS = {
    "mini": {
        "model_id": "NeoQuasar/Kronos-mini",
        "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-2k",
        "max_context": 2048,
    },
    "small": {
        "model_id": "NeoQuasar/Kronos-small",
        "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-base",
        "max_context": 512,
    },
    "base": {
        "model_id": "NeoQuasar/Kronos-base",
        "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-base",
        "max_context": 512,
    },
}


def resolve_device(requested: str | None) -> str:
    choice = (requested or "auto").strip().lower()
    if choice in {"", "auto"}:
        if torch.cuda.is_available():
            return "cuda:0"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if choice == "cuda":
        return "cuda:0"
    if choice not in {"cpu", "mps"} and not choice.startswith("cuda"):
        raise ValueError("device must be auto, cpu, cuda, cuda:N, or mps")
    return choice


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_predictor(model_name: str, device: str):
    """Load tokenizer and Kronos weights and wrap them in ``KronosPredictor``."""
    key = model_name.strip().lower()
    if key not in MODELS:
        raise ValueError(f"model must be one of: {', '.join(MODELS)}")
    spec = MODELS[key]
    modules = load_kronos_modules()
    tokenizer = modules.KronosTokenizer.from_pretrained(spec["tokenizer_id"])
    model = modules.Kronos.from_pretrained(spec["model_id"])
    # Dropout is on by default. Forecasts need eval mode.
    tokenizer.eval()
    model.eval()
    predictor = modules.KronosPredictor(
        model,
        tokenizer,
        device=device,
        max_context=spec["max_context"],
    )
    predictor.model.eval()
    predictor.tokenizer.eval()
    return predictor, spec


def _timestamp_series(values) -> pd.Series:
    stamps = pd.to_datetime(values, utc=True)
    return pd.Series(stamps).reset_index(drop=True)


def _model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    columns = ["open", "high", "low", "close", "volume", "amount"]
    out = frame.loc[:, columns].reset_index(drop=True)
    if out[columns].isnull().to_numpy().any():
        raise ValueError("input candles contain NaN values")
    return out


def predict_paths(predictor, history: pd.DataFrame, y_timestamps: pd.Series, pred_len: int, temperature: float, top_k: int, top_p: float, sample_count: int, verbose: bool):
    x_timestamps = _timestamp_series(history["timestamps"])
    y_timestamps = _timestamp_series(y_timestamps)
    if len(y_timestamps) != pred_len:
        raise ValueError(f"need {pred_len} future timestamps, got {len(y_timestamps)}")
    if len(x_timestamps) != len(history):
        raise ValueError("history timestamps and rows do not match")
    paths = predictor.predict_paths(
        df=_model_frame(history),
        x_timestamp=x_timestamps,
        y_timestamp=y_timestamps,
        pred_len=pred_len,
        T=temperature,
        top_k=top_k,
        top_p=top_p,
        sample_count=sample_count,
        verbose=verbose,
    )
    return np.asarray(paths), y_timestamps


def default_forecast_paths(symbol: str, timeframe: str) -> tuple[Path, Path]:
    stem = f"{safe_symbol(symbol)}_{timeframe}_forecast"
    directory = Path("outputs")
    return directory / f"{stem}.png", directory / f"{stem}.json"


def default_backtest_path(symbol: str, timeframe: str) -> Path:
    stem = f"{safe_symbol(symbol)}_{timeframe}_backtest"
    return Path("outputs") / f"{stem}.json"


def write_json(payload: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def run_forecast(
    *,
    history: pd.DataFrame,
    predictor,
    spec: dict,
    symbol: str,
    timeframe: str,
    market: str,
    source: str,
    device: str,
    pred_len: int,
    sample_count: int,
    temperature: float,
    top_p: float,
    top_k: int,
    lower_q: float,
    upper_q: float,
    seed: int | None,
    chart_path: Path | None,
    json_path: Path | None,
    verbose: bool = True,
) -> dict:
    started = time.perf_counter()
    last_stamp = pd.Timestamp(history["timestamps"].iloc[-1])
    y_timestamps = future_timestamps(last_stamp, timeframe, pred_len, market)
    paths, y_timestamps = predict_paths(
        predictor,
        history,
        y_timestamps,
        pred_len,
        temperature,
        top_k,
        top_p,
        sample_count,
        verbose,
    )
    forecast, summary = forecast_from_paths(
        paths,
        y_timestamps,
        float(history["close"].iloc[-1]),
        lower_q=lower_q,
        upper_q=upper_q,
    )
    elapsed = time.perf_counter() - started
    payload = build_forecast_payload(
        symbol=symbol,
        timeframe=timeframe,
        market=market,
        source=source,
        model_id=spec["model_id"],
        tokenizer_id=spec["tokenizer_id"],
        device=device,
        lookback=len(history),
        max_context=spec["max_context"],
        history=history,
        forecast=forecast,
        summary=summary,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
        elapsed_seconds=elapsed,
    )
    if json_path is not None:
        write_json(payload, json_path)
    if chart_path is not None:
        confidence = summary["confidence"]
        confidence_text = "n/a" if confidence is None else f"{confidence:.2f}"
        subtitle = (
            f"{source}  ·  lookback {len(history)}  ·  {device}  ·  "
            f"{sample_count} samples  ·  confidence {confidence_text}"
        )
        plot_forecast(
            history,
            forecast,
            summary,
            chart_path,
            title=f"{symbol}  {timeframe}  {spec['model_id'].split('/')[-1]}",
            subtitle=subtitle,
        )
    payload["_summary_obj"] = summary
    payload["_forecast_frame"] = forecast
    return payload


def run_backtest(
    *,
    history: pd.DataFrame,
    predictor,
    spec: dict,
    symbol: str,
    timeframe: str,
    market: str,
    source: str,
    device: str,
    lookback: int,
    pred_len: int,
    n_windows: int,
    stride: int,
    sample_count: int,
    temperature: float,
    top_p: float,
    top_k: int,
    json_path: Path | None,
    verbose: bool = False,
) -> dict:
    started = time.perf_counter()
    slices = walk_forward_slices(len(history), lookback, pred_len, n_windows, stride)
    windows = []
    for index, (start, end) in enumerate(slices, start=1):
        context = history.iloc[start:end].reset_index(drop=True)
        future = history.iloc[end : end + pred_len].reset_index(drop=True)
        y_timestamps = _timestamp_series(future["timestamps"])
        print(
            f"window {index}/{n_windows}: context ends {_timestamp_series(context['timestamps']).iloc[-1]}",
            flush=True,
        )
        paths, y_timestamps = predict_paths(
            predictor,
            context,
            y_timestamps,
            pred_len,
            temperature,
            top_k,
            top_p,
            sample_count,
            verbose,
        )
        median_close = np.median(paths[:, :, 3], axis=0)
        windows.append(
            {
                "context_end": context["timestamps"].iloc[-1],
                "forecast_timestamps": list(y_timestamps),
                "last_close": float(context["close"].iloc[-1]),
                "pred_close": median_close,
                "actual_close": future["close"].to_numpy(dtype=float),
            }
        )

    metrics = evaluate_windows(
        [
            {
                "last_close": window["last_close"],
                "pred_close": window["pred_close"],
                "actual_close": window["actual_close"],
            }
            for window in windows
        ]
    )
    elapsed = time.perf_counter() - started
    payload = build_backtest_payload(
        symbol=symbol,
        timeframe=timeframe,
        market=market,
        source=source,
        model_id=spec["model_id"],
        device=device,
        lookback=lookback,
        pred_len=pred_len,
        stride=stride,
        sample_count=sample_count,
        metrics=metrics,
        windows=windows,
        elapsed_seconds=elapsed,
    )
    if json_path is not None:
        write_json(payload, json_path)
    return payload
