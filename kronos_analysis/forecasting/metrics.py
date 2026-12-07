"""Walk-forward scores, a round-trip fee, and a binomial check against 50%."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def _mae(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - actual)))


def _mape_pct(pred: np.ndarray, actual: np.ndarray) -> float:
    denom = np.maximum(np.abs(actual), 1e-12)
    return float(np.mean(np.abs(pred - actual) / denom) * 100.0)


def _skill(model_mae: float, baseline_mae: float) -> float | None:
    if baseline_mae == 0.0:
        return 1.0 if model_mae == 0.0 else None
    return float(1.0 - model_mae / baseline_mae)


def _compound(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    equity = float(np.prod(1.0 + returns))
    return equity - 1.0


def score_close_forecasts(
    last_closes: np.ndarray,
    pred_paths: np.ndarray,
    actual_paths: np.ndarray,
    fee_bps: float = 8.0,
    min_binomial_n: int = 30,
) -> dict:
    """Score horizon direction, path error, and a long/short held for ``pred_len``.

    Fee is a round trip charged once per window when a position is open,
    because the windows do not overlap: enter at the context close, exit at
    the horizon close. ``fee_bps`` is in basis points of notional (8 = 0.08%).
    """
    last = np.asarray(last_closes, dtype=float)
    pred = np.asarray(pred_paths, dtype=float)
    actual = np.asarray(actual_paths, dtype=float)
    if pred.shape != actual.shape or pred.ndim != 2:
        raise ValueError("pred and actual paths must share shape (windows, pred_len)")
    if last.shape != (pred.shape[0],):
        raise ValueError("last_closes must have one value per window")
    if len(last) == 0:
        raise ValueError("no windows to score")
    if not np.isfinite(last).all() or not np.isfinite(pred).all() or not np.isfinite(actual).all():
        raise ValueError("scores received non-finite prices")

    horizon_pred = pred[:, -1]
    horizon_actual = actual[:, -1]
    pred_sign = np.sign(horizon_pred - last)
    actual_sign = np.sign(horizon_actual - last)
    correct = pred_sign == actual_sign
    positioned = pred_sign != 0
    binomial_n = int(np.sum(positioned))
    binomial_correct = int(np.sum(correct & positioned))
    if binomial_n == 0:
        p_value = None
    else:
        p_value = float(binomtest(binomial_correct, binomial_n, 0.5, alternative="two-sided").pvalue)

    market = (horizon_actual - last) / last
    gross = pred_sign * market
    fee_rate = float(fee_bps) / 10_000.0
    net = gross - np.abs(pred_sign) * fee_rate
    trades = gross[positioned]
    hit_rate = float(np.mean(trades > 0)) if len(trades) else None
    always_up = actual_sign > 0

    flat_pred = np.repeat(last[:, None], pred.shape[1], axis=1)
    path_mae = _mae(pred, actual)
    horizon_mae = _mae(horizon_pred, horizon_actual)
    base_path = _mae(flat_pred, actual)
    base_horizon = _mae(last, horizon_actual)

    return {
        "n_windows": int(len(last)),
        "pred_len": int(pred.shape[1]),
        "horizon_direction_accuracy": float(np.mean(correct)),
        "horizon_direction_correct": int(np.sum(correct)),
        "always_up_accuracy": float(np.mean(always_up)),
        "path_mae": path_mae,
        "path_mape_pct": _mape_pct(pred, actual),
        "horizon_mae": horizon_mae,
        "horizon_mape_pct": _mape_pct(horizon_pred, horizon_actual),
        "persistence_path_mae": base_path,
        "persistence_path_mape_pct": _mape_pct(flat_pred, actual),
        "persistence_horizon_mae": base_horizon,
        "persistence_horizon_mape_pct": _mape_pct(last, horizon_actual),
        "path_mae_skill": _skill(path_mae, base_path),
        "horizon_mae_skill": _skill(horizon_mae, base_horizon),
        "binomial_n": binomial_n,
        "binomial_correct": binomial_correct,
        "binomial_p_value": p_value,
        "distinguishable_from_50pct": bool(
            p_value is not None and binomial_n >= min_binomial_n and p_value < 0.05
        ),
        "n_trades": int(binomial_n),
        "hit_rate": hit_rate,
        "cumulative_return_gross": _compound(gross),
        "cumulative_return_net": _compound(net),
        "buy_and_hold_return": _compound(market),
        "fee_bps_round_trip": float(fee_bps),
    }


def score_signed_positions(
    last_closes: np.ndarray,
    positions: np.ndarray,
    actual_horizon: np.ndarray,
    fee_bps: float = 8.0,
    min_binomial_n: int = 30,
) -> dict:
    """Direction and trading scores when the signal is only a sign, not a price path."""
    last = np.asarray(last_closes, dtype=float)
    position = np.sign(np.asarray(positions, dtype=float))
    horizon = np.asarray(actual_horizon, dtype=float)
    if last.shape != position.shape or last.shape != horizon.shape:
        raise ValueError("position score inputs must share one axis")
    actual_sign = np.sign(horizon - last)
    correct = position == actual_sign
    positioned = position != 0
    binomial_n = int(np.sum(positioned))
    binomial_correct = int(np.sum(correct & positioned))
    if binomial_n == 0:
        p_value = None
    else:
        p_value = float(binomtest(binomial_correct, binomial_n, 0.5, alternative="two-sided").pvalue)
    market = (horizon - last) / last
    gross = position * market
    fee_rate = float(fee_bps) / 10_000.0
    net = gross - np.abs(position) * fee_rate
    trades = gross[positioned]
    return {
        "n_windows": int(len(last)),
        "horizon_direction_accuracy": float(np.mean(correct)),
        "horizon_direction_correct": int(np.sum(correct)),
        "always_up_accuracy": float(np.mean(actual_sign > 0)),
        "path_mae": None,
        "path_mape_pct": None,
        "horizon_mae": None,
        "horizon_mape_pct": None,
        "path_mae_skill": None,
        "horizon_mae_skill": None,
        "binomial_n": binomial_n,
        "binomial_correct": binomial_correct,
        "binomial_p_value": p_value,
        "distinguishable_from_50pct": bool(
            p_value is not None and binomial_n >= min_binomial_n and p_value < 0.05
        ),
        "n_trades": binomial_n,
        "hit_rate": float(np.mean(trades > 0)) if len(trades) else None,
        "cumulative_return_gross": _compound(gross),
        "cumulative_return_net": _compound(net),
        "buy_and_hold_return": _compound(market),
        "fee_bps_round_trip": float(fee_bps),
        "note": "Vote is a direction only. MAE is not defined for it.",
    }
