"""Combine model paths without looking at the period being scored.

Weights are fit by least squares on an earlier validation block only.
They are nonnegative and sum to one. The test block is not an input.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def fit_simplex_weights(predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Fit ``predicted @ weights ≈ actual`` on validation horizon closes.

    ``predicted`` has shape ``(n_windows, n_models)``. ``actual`` has shape
    ``(n_windows,)``.
    """
    matrix = np.asarray(predicted, dtype=float)
    target = np.asarray(actual, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("predicted must have shape (windows, models)")
    if target.shape != (matrix.shape[0],):
        raise ValueError("actual length must match the validation windows")
    if not np.isfinite(matrix).all() or not np.isfinite(target).all():
        raise ValueError("weight fit received non-finite values")
    n_models = matrix.shape[1]
    if n_models == 1:
        return np.ones(1, dtype=float)
    equal = np.full(n_models, 1.0 / n_models)

    def objective(weights: np.ndarray) -> float:
        residual = matrix @ weights - target
        return float(np.dot(residual, residual) / len(target))

    result = minimize(
        objective,
        equal,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},
        options={"maxiter": 300, "ftol": 1e-14},
    )
    if not result.success:
        errors = np.mean(np.abs(matrix - target[:, None]), axis=0)
        inverse = 1.0 / np.maximum(errors, 1e-8)
        return inverse / inverse.sum()
    weights = np.clip(np.asarray(result.x, dtype=float), 0.0, None)
    total = float(weights.sum())
    if total <= 0.0:
        return equal
    return weights / total


def combine_paths(paths: np.ndarray, weights: np.ndarray | None, how: str) -> np.ndarray:
    """``paths`` is ``(n_models, pred_len)`` for one window, or ``(n_windows, n_models, pred_len)``."""
    array = np.asarray(paths, dtype=float)
    if how == "median":
        return np.median(array, axis=-2 if array.ndim == 3 else 0)
    if how == "mean":
        return np.mean(array, axis=-2 if array.ndim == 3 else 0)
    if how != "weighted":
        raise ValueError(f"unknown combine method {how}")
    if weights is None:
        raise ValueError("weighted combine needs weights")
    weights = np.asarray(weights, dtype=float)
    if array.ndim == 2:
        return np.tensordot(weights, array, axes=(0, 0))
    return np.tensordot(array, weights, axes=([1], [0]))


def direction_of(last_close: float, horizon_close: float) -> str:
    if horizon_close > last_close:
        return "up"
    if horizon_close < last_close:
        return "down"
    return "flat"


def vote_directions(last_closes: np.ndarray, horizon_closes: np.ndarray) -> np.ndarray:
    """Majority sign across models.

    ``horizon_closes`` is ``(n_windows, n_models)``. Returns signs in ``{-1, 0, 1}``.
    A tie, including every model flat, votes flat.
    """
    last = np.asarray(last_closes, dtype=float)[:, None]
    signs = np.sign(np.asarray(horizon_closes, dtype=float) - last)
    score = signs.sum(axis=1)
    voted = np.sign(score)
    return voted
