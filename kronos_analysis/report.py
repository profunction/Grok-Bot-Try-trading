"""JSON documents for forecast and backtest results."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from kronos_analysis import DISCLAIMER, DISCLAIMER_ZH, __version__


def _iso(value) -> str:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.isoformat()


def _num(value):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def forecast_records(frame: pd.DataFrame) -> list[dict]:
    records = []
    for row in frame.itertuples(index=False):
        records.append(
            {
                "timestamp": _iso(row.timestamps),
                "open": _num(row.open),
                "high": _num(row.high),
                "low": _num(row.low),
                "close": _num(row.close),
                "close_lower": _num(row.close_lower),
                "close_upper": _num(row.close_upper),
                "volume": _num(row.volume),
                "amount": _num(row.amount),
            }
        )
    return records


def build_forecast_payload(
    *,
    symbol: str,
    timeframe: str,
    market: str,
    source: str,
    model_id: str,
    tokenizer_id: str,
    device: str,
    lookback: int,
    max_context: int,
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    summary: dict,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int | None,
    elapsed_seconds: float,
) -> dict:
    last = history.iloc[-1]
    confidence = summary["confidence"]
    return {
        "schema_version": 1,
        "tool_version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "timeframe": timeframe,
        "market": market,
        "source": source,
        "model": model_id,
        "tokenizer": tokenizer_id,
        "device": device,
        "as_of": _iso(last["timestamps"]),
        "last_close": _num(last["close"]),
        "history_bars": int(len(history)),
        "history_start": _iso(history.iloc[0]["timestamps"]),
        "inputs": {
            "lookback": int(lookback),
            "max_context": int(max_context),
            "pred_len": int(len(forecast)),
            "sample_count": int(summary["sample_count"]),
            "temperature": _num(temperature),
            "top_p": _num(top_p),
            "top_k": int(top_k),
            "lower_quantile": _num(summary["lower_quantile"]),
            "upper_quantile": _num(summary["upper_quantile"]),
            "seed": seed,
        },
        "summary": {
            "direction": summary["direction"],
            "expected_pct_change": _num(summary["expected_pct_change"]),
            "confidence": None if confidence is None else _num(confidence),
            "sample_agreement": _num(summary["sample_agreement"]),
            "relative_band_width": _num(summary["relative_band_width"]),
            "horizon_close_median": _num(summary["horizon_close_median"]),
            "horizon_close_lower": _num(summary["horizon_close_lower"]),
            "horizon_close_upper": _num(summary["horizon_close_upper"]),
            "horizon_sample_closes": [_num(value) for value in summary["horizon_sample_closes"]],
        },
        "forecast": forecast_records(forecast),
        "elapsed_seconds": _num(elapsed_seconds),
        "disclaimer": DISCLAIMER,
        "disclaimer_zh": DISCLAIMER_ZH,
    }


def build_backtest_payload(
    *,
    symbol: str,
    timeframe: str,
    market: str,
    source: str,
    model_id: str,
    device: str,
    lookback: int,
    pred_len: int,
    stride: int,
    sample_count: int,
    metrics: dict,
    windows: list[dict],
    elapsed_seconds: float,
) -> dict:
    serialized = []
    for window, direction in zip(windows, metrics["window_directions"]):
        serialized.append(
            {
                "context_end": _iso(window["context_end"]),
                "last_close": _num(window["last_close"]),
                "horizon_pred": _num(window["pred_close"][-1]),
                "horizon_actual": _num(window["actual_close"][-1]),
                "pred_direction": direction["pred_direction"],
                "actual_direction": direction["actual_direction"],
                "direction_correct": direction["direction_correct"],
                "forecast_timestamps": [_iso(stamp) for stamp in window["forecast_timestamps"]],
                "pred_close": [_num(value) for value in window["pred_close"]],
                "actual_close": [_num(value) for value in window["actual_close"]],
            }
        )
    public_metrics = {
        key: _num(value) if key != "window_directions" else value
        for key, value in metrics.items()
        if key != "window_directions"
    }
    return {
        "schema_version": 1,
        "tool_version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "timeframe": timeframe,
        "market": market,
        "source": source,
        "model": model_id,
        "device": device,
        "inputs": {
            "lookback": int(lookback),
            "pred_len": int(pred_len),
            "windows": int(metrics["n_windows"]),
            "stride": int(stride),
            "sample_count": int(sample_count),
        },
        "metrics": public_metrics,
        "windows": serialized,
        "elapsed_seconds": _num(elapsed_seconds),
        "baseline": "last-close persistence: every future close is predicted as the last observed close",
        "note": (
            "Skill is 1 - model_MAE / persistence_MAE. Positive skill means the model "
            "was closer than predicting a flat close. A short walk-forward is a smoke "
            "check, not a conclusive study. Direction accuracy near 50% is a coin flip."
        ),
        "disclaimer": DISCLAIMER,
        "disclaimer_zh": DISCLAIMER_ZH,
    }
