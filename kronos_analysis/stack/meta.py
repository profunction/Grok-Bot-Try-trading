"""Ridge stack with a frozen design.

The penalty, the feature set, and the abstain rule are constants. They are
not chosen by searching the test or hold-out accuracy. The hold-out model is
fit once on earlier windows and then left alone.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binomtest

# Locked before any stacked result was computed.
RIDGE_ALPHA = 10.0
MIN_TRAIN = 16
N_TEST = 120
N_HOLDOUT = 24
NORMAL_10_90_Z = 1.2815515655446004
# For a normal residual, E[|r|] = std * sqrt(2/pi), so std = E[|r|] * sqrt(pi/2).
ABS_TO_STD = math.sqrt(math.pi / 2.0)
COVERAGE_FRACTIONS = (1.0, 0.5, 0.25, 0.10, 0.05)
FEE_BPS = 8.0
# Pre-specified operating point: trade the more confident half. Not optimized.
ABSTAIN_FRACTION = 0.5


def fit_ridge(features: np.ndarray, target: np.ndarray, alpha: float = RIDGE_ALPHA):
    """Standardize with training moments and ridge-penalize every slope."""
    matrix = np.asarray(features, dtype=float)
    target = np.asarray(target, dtype=float)
    if matrix.ndim != 2 or len(matrix) != len(target) or len(matrix) < 2:
        raise ValueError("ridge needs at least two rows")
    center = np.nanmedian(matrix, axis=0)
    center = np.where(np.isfinite(center), center, 0.0)
    filled = np.where(np.isfinite(matrix), matrix, center)
    scale = filled.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    standardized = (filled - center) / scale
    design = np.column_stack([np.ones(len(standardized)), standardized])
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    gram = design.T @ design + alpha * penalty
    coef = np.linalg.solve(gram, design.T @ target)
    return {"coef": coef, "center": center, "scale": scale}


def predict_ridge(model: dict, features: np.ndarray) -> np.ndarray:
    matrix = np.asarray(features, dtype=float)
    filled = np.where(np.isfinite(matrix), matrix, model["center"])
    standardized = (filled - model["center"]) / model["scale"]
    design = np.column_stack([np.ones(len(standardized)), standardized])
    return design @ model["coef"]


def training_indices(test_index: int) -> np.ndarray:
    """Windows whose labels are finished before this origin.

    Non-overlapping horizons mean window ``t-1`` ends exactly at this origin,
    so it is known. Nothing at or after ``test_index`` is included.
    """
    if test_index < 1:
        raise ValueError("the first window has no training history")
    return np.arange(0, test_index)


def walk_forward_predict(
    features: np.ndarray,
    returns: np.ndarray,
    *,
    min_train: int = MIN_TRAIN,
    n_test: int = N_TEST,
    n_holdout: int = N_HOLDOUT,
    alpha: float = RIDGE_ALPHA,
) -> dict:
    """Expanding ridge through the test block, then a frozen model on the hold-out.

    ``returns`` are the realized horizon returns. Row ``t`` is the label of
    window ``t`` and is never a feature of window ``t``.
    """
    features = np.asarray(features, dtype=float)
    returns = np.asarray(returns, dtype=float)
    n_rows = len(returns)
    if features.shape[0] != n_rows:
        raise ValueError("features and returns must have one row per window")
    if n_rows != min_train + n_test + n_holdout:
        raise ValueError(
            f"expected {min_train}+{n_test}+{n_holdout} windows, got {n_rows}"
        )
    absolute = np.abs(returns)
    mean_hat = np.full(n_rows, np.nan)
    abs_hat = np.full(n_rows, np.nan)
    test_start = min_train
    holdout_start = min_train + n_test

    for index in range(test_start, holdout_start):
        train = training_indices(index)
        mean_model = fit_ridge(features[train], returns[train], alpha)
        abs_model = fit_ridge(features[train], absolute[train], alpha)
        mean_hat[index] = predict_ridge(mean_model, features[index : index + 1])[0]
        abs_hat[index] = predict_ridge(abs_model, features[index : index + 1])[0]

    frozen_mean = fit_ridge(features[:holdout_start], returns[:holdout_start], alpha)
    frozen_abs = fit_ridge(features[:holdout_start], absolute[:holdout_start], alpha)
    mean_hat[holdout_start:] = predict_ridge(frozen_mean, features[holdout_start:])
    abs_hat[holdout_start:] = predict_ridge(frozen_abs, features[holdout_start:])
    return {
        "mean": mean_hat,
        "abs_move": np.maximum(abs_hat, 1e-8),
        "test_slice": slice(test_start, holdout_start),
        "holdout_slice": slice(holdout_start, n_rows),
        "frozen_mean": frozen_mean,
        "frozen_abs": frozen_abs,
    }


def confidence_and_band(mean: np.ndarray, abs_move: np.ndarray) -> dict:
    std = np.maximum(abs_move, 1e-8) * ABS_TO_STD
    half = NORMAL_10_90_Z * std
    confidence = np.abs(mean) / np.maximum(std, 1e-8)
    return {
        "std": std,
        "lower": mean - half,
        "upper": mean + half,
        "confidence": confidence,
    }


def _compound(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    return float(np.prod(1.0 + returns) - 1.0)


def score_returns(
    last_closes: np.ndarray,
    predicted_return: np.ndarray,
    actual_return: np.ndarray,
    fee_bps: float = FEE_BPS,
    min_binomial_n: int = 30,
) -> dict:
    last = np.asarray(last_closes, dtype=float)
    predicted = np.asarray(predicted_return, dtype=float)
    actual = np.asarray(actual_return, dtype=float)
    pred_sign = np.sign(predicted)
    actual_sign = np.sign(actual)
    correct = pred_sign == actual_sign
    positioned = pred_sign != 0
    n_calls = int(np.sum(positioned))
    n_correct = int(np.sum(correct & positioned))
    p_value = None
    if n_calls:
        p_value = float(binomtest(n_correct, n_calls, 0.5, alternative="two-sided").pvalue)
    gross = pred_sign * actual
    net = gross - np.abs(pred_sign) * (fee_bps / 10_000.0)
    horizon_price = last * (1.0 + predicted)
    actual_price = last * (1.0 + actual)
    flat_price = last
    model_mae = float(np.mean(np.abs(horizon_price - actual_price)))
    flat_mae = float(np.mean(np.abs(flat_price - actual_price)))
    skill = None if flat_mae == 0 else float(1.0 - model_mae / flat_mae)
    return {
        "n_windows": int(len(actual)),
        "horizon_direction_accuracy": float(np.mean(correct)) if len(actual) else None,
        "horizon_direction_correct": int(np.sum(correct)),
        "binomial_n": n_calls,
        "binomial_correct": n_correct,
        "binomial_p_value": p_value,
        "distinguishable_from_50pct": bool(p_value is not None and n_calls >= min_binomial_n and p_value < 0.05),
        "horizon_mae": model_mae,
        "horizon_mae_skill": skill,
        "cumulative_return_gross": _compound(gross),
        "cumulative_return_net": _compound(net),
        "buy_and_hold_return": _compound(actual),
        "fee_bps_round_trip": fee_bps,
    }


def coverage_curve(
    confidence: np.ndarray,
    predicted_return: np.ndarray,
    actual_return: np.ndarray,
    fractions: tuple[float, ...] = COVERAGE_FRACTIONS,
    fee_bps: float = FEE_BPS,
) -> list[dict]:
    """Accuracy among the most confident fraction of windows.

    The fraction is a rank of confidence, not a threshold fit to the labels.
    """
    confidence = np.asarray(confidence, dtype=float)
    predicted = np.asarray(predicted_return, dtype=float)
    actual = np.asarray(actual_return, dtype=float)
    order = np.argsort(-confidence, kind="mergesort")
    rows = []
    n_rows = len(order)
    for fraction in fractions:
        count = max(1, int(round(n_rows * fraction)))
        chosen = order[:count]
        scored = score_returns(
            np.ones(count),
            predicted[chosen],
            actual[chosen],
            fee_bps=fee_bps,
        )
        scored["fraction"] = float(fraction)
        scored["n_signals"] = count
        rows.append(scored)
    return rows


def interval_report(
    mean: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    actual: np.ndarray,
    baseline_std: np.ndarray,
) -> dict:
    """10-90% band coverage against a scaled rolling-volatility baseline."""
    actual = np.asarray(actual, dtype=float)
    covered = (actual >= lower) & (actual <= upper)
    width = np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)
    base = np.asarray(baseline_std, dtype=float)
    fallback = np.nanmedian(base) if np.isfinite(base).any() else 0.0
    base = np.where(np.isfinite(base), base, fallback)
    base_half = NORMAL_10_90_Z * base
    base_covered = np.abs(actual) <= base_half
    return {
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(width)),
        "baseline_coverage": float(np.mean(base_covered)),
        "baseline_mean_width": float(np.mean(2.0 * base_half)),
        "target_coverage": 0.80,
    }


def highest_supported_threshold(curve: list[dict], min_n: int = 30) -> dict | None:
    """Most selective pre-listed fraction that beats 50% with enough signals.

    Fractions are examined from the smallest upward. This does not search
    arbitrary thresholds, and a result here is still one of several looks.
    """
    supported = [
        row
        for row in curve
        if row["n_signals"] >= min_n and row.get("distinguishable_from_50pct") and row["horizon_direction_accuracy"] > 0.5
    ]
    if not supported:
        return None
    return min(supported, key=lambda row: row["fraction"])
