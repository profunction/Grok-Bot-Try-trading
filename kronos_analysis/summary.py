"""Probabilistic forecast summary and walk-forward error metrics.

These functions are pure: they do not load Kronos or touch the network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["open", "high", "low", "close", "volume", "amount"]


def _direction_from_sign(sign: float) -> str:
    if sign > 0:
        return "up"
    if sign < 0:
        return "down"
    return "flat"


def summarize_closes(
    sample_closes: np.ndarray,
    last_close: float,
    lower_q: float = 0.1,
    upper_q: float = 0.9,
) -> dict:
    """Summarize close-price sample paths.

    ``sample_closes`` has shape ``(sample_count, pred_len)``.

    Confidence is defined only when there are at least two paths:

        agreement * (1 - min(relative_band_width / 0.10, 1))

    ``agreement`` is the fraction of horizon closes whose direction matches the
    median path. ``relative_band_width`` is ``(upper - lower) / |last_close|``
    at the horizon. A band at least 10% of price wide drives confidence to 0
    even if every path agrees on the sign. One sample has no spread, so
    confidence is null rather than a fake 1.0.
    """
    closes = np.asarray(sample_closes, dtype=float)
    if closes.ndim != 2 or closes.shape[0] < 1 or closes.shape[1] < 1:
        raise ValueError("sample_closes must have shape (samples, pred_len)")
    if not np.isfinite(closes).all():
        raise ValueError("sample_closes contains non-finite values")
    last = float(last_close)
    if not np.isfinite(last) or last == 0.0:
        raise ValueError("last_close must be a finite non-zero price")
    if not 0.0 <= lower_q < upper_q <= 1.0:
        raise ValueError("quantiles must satisfy 0 <= lower < upper <= 1")

    median = np.median(closes, axis=0)
    lower = np.quantile(closes, lower_q, axis=0)
    upper = np.quantile(closes, upper_q, axis=0)
    lower = np.minimum(lower, median)
    upper = np.maximum(upper, median)

    horizon = float(median[-1])
    pct = (horizon - last) / last * 100.0
    if horizon > last:
        direction = "up"
    elif horizon < last:
        direction = "down"
    else:
        direction = "flat"
    target = {"up": 1.0, "down": -1.0, "flat": 0.0}[direction]
    sample_dirs = np.sign(closes[:, -1] - last)
    agreement = float(np.mean(sample_dirs == target))
    rel_width = float((upper[-1] - lower[-1]) / abs(last))
    if closes.shape[0] < 2:
        confidence = None
    else:
        width_penalty = min(rel_width / 0.10, 1.0)
        confidence = float(np.clip(agreement * (1.0 - width_penalty), 0.0, 1.0))

    return {
        "direction": direction,
        "expected_pct_change": float(pct),
        "confidence": confidence,
        "sample_agreement": agreement,
        "relative_band_width": rel_width,
        "median_close": median,
        "lower_close": lower,
        "upper_close": upper,
        "horizon_close_median": horizon,
        "horizon_close_lower": float(lower[-1]),
        "horizon_close_upper": float(upper[-1]),
        "horizon_sample_closes": [float(value) for value in closes[:, -1]],
        "sample_count": int(closes.shape[0]),
        "lower_quantile": float(lower_q),
        "upper_quantile": float(upper_q),
    }


def enforce_ohlc(open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray):
    """Make independent OHLC medians a valid candle: high >= max(o, c), low <= min(o, c)."""
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    high = np.maximum(high, low)
    return open_, high, low, close


def forecast_from_paths(
    paths: np.ndarray,
    timestamps,
    last_close: float,
    lower_q: float = 0.1,
    upper_q: float = 0.9,
) -> tuple[pd.DataFrame, dict]:
    """Turn ``(samples, pred_len, 6)`` paths into a median candle frame and a summary."""
    array = np.asarray(paths, dtype=float)
    if array.ndim != 3 or array.shape[2] != 6:
        raise ValueError("paths must have shape (samples, pred_len, 6)")
    stamps = pd.to_datetime(pd.Series(timestamps), utc=True)
    if len(stamps) != array.shape[1]:
        raise ValueError("timestamps and pred_len do not match")

    summary = summarize_closes(array[:, :, 3], last_close, lower_q=lower_q, upper_q=upper_q)
    median = np.median(array, axis=0)
    open_, high, low, close = enforce_ohlc(
        median[:, 0],
        median[:, 1],
        median[:, 2],
        summary["median_close"],
    )
    frame = pd.DataFrame(
        {
            "timestamps": stamps.to_numpy(),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "close_lower": summary["lower_close"],
            "close_upper": summary["upper_close"],
            "volume": np.clip(median[:, 4], 0.0, None),
            "amount": np.clip(median[:, 5], 0.0, None),
        }
    )
    return frame, summary


def _mae(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - actual)))


def _mape_pct(pred: np.ndarray, actual: np.ndarray) -> float:
    denom = np.maximum(np.abs(actual), 1e-12)
    return float(np.mean(np.abs(pred - actual) / denom) * 100.0)


def _skill(model_mae: float, baseline_mae: float) -> float | None:
    if baseline_mae == 0.0:
        return 1.0 if model_mae == 0.0 else None
    return float(1.0 - model_mae / baseline_mae)


def _as_1d(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-d sequence")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def evaluate_windows(windows: list[dict]) -> dict:
    """Score median-forecast windows against realized closes and a persistence baseline.

    Each window dict needs ``last_close``, ``pred_close``, and ``actual_close``.
    Persistence predicts that every future close equals ``last_close``.
    Direction accuracy compares the sign of the horizon move, not each bar.
    MAE and MAPE are reported for the full path (every step pooled) and for
    the horizon bar only. Skill is ``1 - model_MAE / persistence_MAE``;
    positive skill means the model was closer than last-close persistence.
    """
    if not windows:
        raise ValueError("no backtest windows")

    pred_parts = []
    actual_parts = []
    base_parts = []
    horizon_pred = []
    horizon_actual = []
    horizon_base = []
    last_closes = []
    directions = []

    for index, window in enumerate(windows):
        last = float(window["last_close"])
        if not np.isfinite(last):
            raise ValueError(f"window {index} last_close is not finite")
        pred = _as_1d(window["pred_close"], f"window {index} pred_close")
        actual = _as_1d(window["actual_close"], f"window {index} actual_close")
        if pred.shape != actual.shape:
            raise ValueError(f"window {index} pred_close and actual_close differ in length")
        baseline = np.full(pred.shape, last, dtype=float)
        pred_parts.append(pred)
        actual_parts.append(actual)
        base_parts.append(baseline)
        horizon_pred.append(float(pred[-1]))
        horizon_actual.append(float(actual[-1]))
        horizon_base.append(last)
        last_closes.append(last)
        pred_sign = float(np.sign(pred[-1] - last))
        actual_sign = float(np.sign(actual[-1] - last))
        directions.append(
            {
                "direction_correct": bool(pred_sign == actual_sign),
                "pred_direction": _direction_from_sign(pred_sign),
                "actual_direction": _direction_from_sign(actual_sign),
            }
        )

    pred_all = np.concatenate(pred_parts)
    actual_all = np.concatenate(actual_parts)
    base_all = np.concatenate(base_parts)
    hp = np.asarray(horizon_pred, dtype=float)
    ha = np.asarray(horizon_actual, dtype=float)
    hb = np.asarray(horizon_base, dtype=float)
    lc = np.asarray(last_closes, dtype=float)
    correct = np.sign(hp - lc) == np.sign(ha - lc)
    path_mae = _mae(pred_all, actual_all)
    horizon_mae = _mae(hp, ha)
    base_path_mae = _mae(base_all, actual_all)
    base_horizon_mae = _mae(hb, ha)

    return {
        "n_windows": len(windows),
        "pred_len": int(len(windows[0]["pred_close"])),
        "horizon_direction_accuracy": float(np.mean(correct)),
        "horizon_direction_correct": int(np.sum(correct)),
        "path_mae": path_mae,
        "path_mape_pct": _mape_pct(pred_all, actual_all),
        "horizon_mae": horizon_mae,
        "horizon_mape_pct": _mape_pct(hp, ha),
        "persistence_path_mae": base_path_mae,
        "persistence_path_mape_pct": _mape_pct(base_all, actual_all),
        "persistence_horizon_mae": base_horizon_mae,
        "persistence_horizon_mape_pct": _mape_pct(hb, ha),
        "path_mae_skill": _skill(path_mae, base_path_mae),
        "horizon_mae_skill": _skill(horizon_mae, base_horizon_mae),
        "window_directions": directions,
    }
