"""Four Timestral-28M upgrades on the same 160-window grid as the baseline.

The package ships inference only: there is no training loss and no LoRA.
Weight fine-tuning would mean reimplementing the block-autoregressive decode.
The feasible no-leakage adaptation is an affine map from the model's horizon
return to the realized return, refit on earlier windows and frozen before the
hold-out. The other three upgrades do not change the weights.

Splits of the 160 windows, locked before this run:
validation is the first 40, the published test is the last 120, and the
hold-out is the last 24 of that test. Thresholds, the conformal quantile, and
the regime choice use the validation block only. A variant is adopted only
when its mean hold-out skill beats baseline Timestral and its skill on the
96 test windows before the hold-out is not worse.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from kronos_analysis.data import fetch_ohlcv
from kronos_analysis.forecasting.runner import json_ready
from kronos_analysis.stack.meta import COVERAGE_FRACTIONS, coverage_curve, score_returns
from kronos_analysis.timeframes import safe_symbol

VAL_WINDOWS = 40
TEST_WINDOWS = 120
HOLDOUT_WINDOWS = 24
N_WINDOWS = VAL_WINDOWS + TEST_WINDOWS
CONTEXTS = (256, 512, 1024, 2048)
PRED_LEN = 6
STRIDE = 6
ADAPTER_LAMBDA = 10.0
CONFORMAL_ALPHA = 0.2
REGIME_MIN_VAL = 8
SKILL_DUST = 1e-4
VARIANTS = (
    "baseline",
    "adapter",
    "multi-mean",
    "multi-median",
    "conformal",
    "conformal-online",
    "quantile",
    "regime-er",
    "regime-rv",
    "regime-adx",
    "combo",
)


def split_bounds(n_rows: int = N_WINDOWS) -> dict[str, slice]:
    if n_rows != VAL_WINDOWS + TEST_WINDOWS:
        raise ValueError(f"expected {N_WINDOWS} windows, got {n_rows}")
    holdout_start = n_rows - HOLDOUT_WINDOWS
    return {
        "validation": slice(0, VAL_WINDOWS),
        "test": slice(VAL_WINDOWS, n_rows),
        "test_before_holdout": slice(VAL_WINDOWS, holdout_start),
        "holdout": slice(holdout_start, n_rows),
    }


def fit_affine(predicted: np.ndarray, actual: np.ndarray, lam: float = ADAPTER_LAMBDA) -> tuple[float, float]:
    """Least squares ``a + b * predicted``, shrunk toward ``a=0``, ``b=1``."""
    predicted = np.asarray(predicted, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if len(predicted) < 8:
        return 0.0, 1.0
    design = np.column_stack([np.ones(len(predicted)), predicted])
    gram = design.T @ design + lam * np.eye(2)
    target = design.T @ actual + np.array([0.0, lam])
    intercept, slope = np.linalg.solve(gram, target)
    return float(intercept), float(slope)


def apply_adapter(predicted: np.ndarray, actual: np.ndarray, holdout_start: int) -> np.ndarray:
    """Expanding adapter. The hold-out uses one fit frozen at its boundary."""
    predicted = np.asarray(predicted, dtype=float)
    actual = np.asarray(actual, dtype=float)
    out = np.zeros(len(predicted), dtype=float)
    frozen = None
    for index in range(len(predicted)):
        if index >= holdout_start:
            if frozen is None:
                frozen = fit_affine(predicted[:holdout_start], actual[:holdout_start])
            intercept, slope = frozen
        else:
            intercept, slope = fit_affine(predicted[:index], actual[:index])
        out[index] = intercept + slope * predicted[index]
    return out


def conformal_quantile(abs_residual: np.ndarray, alpha: float = CONFORMAL_ALPHA) -> float:
    """Finite-sample split-conformal absolute residual quantile."""
    values = np.sort(np.asarray(abs_residual, dtype=float))
    values = values[np.isfinite(values)]
    n_rows = len(values)
    if n_rows < 8:
        return float("inf")
    rank = int(np.ceil((n_rows + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n_rows)
    return float(values[rank - 1])


def online_half_widths(predicted: np.ndarray, actual: np.ndarray, holdout_start: int, val_end: int) -> np.ndarray:
    """Half-width for each window from residuals that have already been realized.

    The hold-out width is frozen from everything before the hold-out.
    """
    predicted = np.asarray(predicted, dtype=float)
    actual = np.asarray(actual, dtype=float)
    widths = np.full(len(predicted), np.inf)
    frozen = None
    for index in range(len(predicted)):
        if index >= holdout_start:
            if frozen is None:
                frozen = conformal_quantile(np.abs(actual[:holdout_start] - predicted[:holdout_start]))
            widths[index] = frozen
        elif index < val_end:
            widths[index] = conformal_quantile(np.abs(actual[:index] - predicted[:index]))
        else:
            widths[index] = conformal_quantile(np.abs(actual[:index] - predicted[:index]))
    return widths


def efficiency_ratio(close: np.ndarray, look: int = 24) -> float:
    if len(close) <= look:
        return float("nan")
    window = close[-(look + 1) :]
    path = float(np.sum(np.abs(np.diff(window))))
    if path <= 0:
        return 0.0
    return float(abs(window[-1] - window[0]) / path)


def realized_vol(close: np.ndarray, look: int = 24) -> float:
    if len(close) <= look:
        return float("nan")
    returns = np.diff(np.log(np.clip(close[-(look + 1) :], 1e-12, None)))
    return float(np.std(returns))


def average_directional_index(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> float:
    """Wilder ADX on a past-only OHLC window. Returns the last value."""
    if len(close) <= period * 2:
        return float("nan")
    up = np.diff(high)
    down = -np.diff(low)
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    true_range = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])),
    )

    def _wilder(values: np.ndarray) -> np.ndarray:
        out = np.full(len(values), np.nan)
        if len(values) < period:
            return out
        out[period - 1] = np.sum(values[:period])
        for index in range(period, len(values)):
            out[index] = out[index - 1] - out[index - 1] / period + values[index]
        return out

    smoothed_range = _wilder(true_range)
    plus_di = 100.0 * _wilder(plus_dm) / np.maximum(smoothed_range, 1e-12)
    minus_di = 100.0 * _wilder(minus_dm) / np.maximum(smoothed_range, 1e-12)
    directional = 100.0 * np.abs(plus_di - minus_di) / np.maximum(plus_di + minus_di, 1e-12)
    finite = np.isfinite(directional)
    if int(np.sum(finite)) < period:
        return float("nan")
    # The first ADX is the mean of the first `period` DX values, then Wilder.
    start = int(np.argmax(finite))
    block = directional[start:]
    if len(block) < period:
        return float("nan")
    adx = float(np.mean(block[:period]))
    for value in block[period:]:
        if not np.isfinite(value):
            continue
        adx = (adx * (period - 1) + float(value)) / period
    return adx


def _return_skill(predicted: np.ndarray, actual: np.ndarray) -> float | None:
    if len(predicted) == 0:
        return None
    base = float(np.mean(np.abs(actual)))
    if base == 0:
        return None
    return float(1.0 - np.mean(np.abs(predicted - actual)) / base)


def choose_regime(feature: np.ndarray, predicted: np.ndarray, actual: np.ndarray, val: slice) -> dict:
    """Pick the validation side of the median with the better horizon skill."""
    values = np.asarray(feature, dtype=float)[val]
    threshold = float(np.nanmedian(values))
    high = values >= threshold
    low = ~high
    skill_high = _return_skill(predicted[val][high], actual[val][high]) if int(np.sum(high)) >= REGIME_MIN_VAL else None
    skill_low = _return_skill(predicted[val][low], actual[val][low]) if int(np.sum(low)) >= REGIME_MIN_VAL else None
    if skill_high is None and skill_low is None:
        side = "all"
    elif skill_low is None or (skill_high is not None and skill_high >= skill_low):
        side = "high"
    else:
        side = "low"
    return {
        "side": side,
        "threshold": threshold,
        "validation_skill_high": skill_high,
        "validation_skill_low": skill_low,
    }


def regime_mask(feature: np.ndarray, choice: dict) -> np.ndarray:
    if choice["side"] == "all":
        return np.ones(len(feature), dtype=bool)
    values = np.asarray(feature, dtype=float)
    if choice["side"] == "high":
        return values >= choice["threshold"]
    return values < choice["threshold"]


def _gate(predicted: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    out = np.array(predicted, dtype=float, copy=True)
    out[~allowed] = 0.0
    return out


def _slice_report(predicted: np.ndarray, actual: np.ndarray, sl: slice, confidence: np.ndarray | None = None) -> dict:
    pred = np.asarray(predicted, dtype=float)[sl]
    act = np.asarray(actual, dtype=float)[sl]
    scored = score_returns(np.ones(len(pred)), pred, act)
    signalled = np.sign(pred) != 0
    n_signalled = int(np.sum(signalled))
    if n_signalled:
        signal_scores = score_returns(np.ones(n_signalled), pred[signalled], act[signalled])
    else:
        signal_scores = None
    curve = None
    if confidence is not None:
        conf = np.nan_to_num(np.asarray(confidence, dtype=float)[sl], nan=0.0)
        curve = coverage_curve(conf, pred, act, fractions=COVERAGE_FRACTIONS)
    return {
        "scores": scored,
        "percent_signalled": float(np.mean(signalled)) if len(pred) else None,
        "n_signalled": n_signalled,
        "signalled": None if signal_scores is None else signal_scores,
        "coverage_curve": curve,
    }


def _confidence(predicted: np.ndarray, half_width: np.ndarray) -> np.ndarray:
    return np.abs(predicted) / np.maximum(half_width, 1e-8)


def evaluate_series(bundle: dict) -> dict:
    """Score every variant. ``bundle`` holds past-only features and forecasts."""
    actual = np.asarray(bundle["actual"], dtype=float)
    baseline = np.asarray(bundle["baseline"], dtype=float)
    bounds = split_bounds(len(actual))
    holdout_start = bounds["holdout"].start
    val = bounds["validation"]
    contexts = bundle["contexts"]
    stacked = np.column_stack([contexts[length] for length in sorted(contexts)])
    multi_mean = np.nanmean(stacked, axis=1)
    multi_median = np.nanmedian(stacked, axis=1)
    adapted = apply_adapter(baseline, actual, holdout_start)
    adapter_coef = fit_affine(baseline[:holdout_start], actual[:holdout_start])
    half_split = np.full(len(actual), conformal_quantile(np.abs(actual[val] - baseline[val])))
    half_online = online_half_widths(baseline, actual, holdout_start, val.stop)
    q10 = np.asarray(bundle["q10"], dtype=float)
    q90 = np.asarray(bundle["q90"], dtype=float)
    quantile_pass = (q10 > 0) | (q90 < 0)
    conformal_pass = np.abs(baseline) > half_split
    online_pass = np.abs(baseline) > half_online
    regime_choices = {}
    regime_pass = {}
    for name, feature in bundle["regimes"].items():
        choice = choose_regime(feature, baseline, actual, val)
        regime_choices[name] = choice
        regime_pass[name] = regime_mask(feature, choice)
    combo_half = np.full(len(actual), conformal_quantile(np.abs(actual[val] - multi_mean[val])))
    combo_pass = regime_pass["er"] & (np.abs(multi_mean) > combo_half)
    point = {
        "baseline": baseline,
        "adapter": adapted,
        "multi-mean": multi_mean,
        "multi-median": multi_median,
        "conformal": _gate(baseline, conformal_pass),
        "conformal-online": _gate(baseline, online_pass),
        "quantile": _gate(baseline, quantile_pass),
        "regime-er": _gate(baseline, regime_pass["er"]),
        "regime-rv": _gate(baseline, regime_pass["rv"]),
        "regime-adx": _gate(baseline, regime_pass["adx"]),
        "combo": _gate(multi_mean, combo_pass),
    }
    native_half = np.maximum((q90 - q10) / 2.0, 1e-8)
    context_count = np.sum(np.isfinite(stacked), axis=1)
    context_spread = np.nanstd(stacked, axis=1)
    context_spread = np.where(context_count >= 2, context_spread, native_half)
    confidence = {
        "baseline": _confidence(baseline, native_half),
        "adapter": _confidence(adapted, native_half),
        "multi-mean": _confidence(multi_mean, context_spread),
        "multi-median": _confidence(multi_median, context_spread),
        "conformal": _confidence(baseline, half_split),
        "conformal-online": _confidence(baseline, half_online),
        "quantile": _confidence(baseline, native_half),
        "regime-er": _confidence(baseline, native_half),
        "regime-rv": _confidence(baseline, native_half),
        "regime-adx": _confidence(baseline, native_half),
        "combo": _confidence(multi_mean, combo_half),
    }
    reports = {}
    for name in VARIANTS:
        reports[name] = {
            "test": _slice_report(point[name], actual, bounds["test"], confidence[name]),
            "test_before_holdout": _slice_report(point[name], actual, bounds["test_before_holdout"], None),
            "holdout": _slice_report(point[name], actual, bounds["holdout"], confidence[name]),
        }
    coverage = {
        "conformal_test": _coverage(actual[bounds["test"]], baseline[bounds["test"]], half_split[bounds["test"]]),
        "conformal_holdout": _coverage(actual[bounds["holdout"]], baseline[bounds["holdout"]], half_split[bounds["holdout"]]),
        "quantile_test": _coverage(actual[bounds["test"]], np.zeros(bounds["test"].stop - bounds["test"].start), None, q10[bounds["test"]], q90[bounds["test"]]),
        "quantile_holdout": _coverage(
            actual[bounds["holdout"]],
            np.zeros(bounds["holdout"].stop - bounds["holdout"].start),
            None,
            q10[bounds["holdout"]],
            q90[bounds["holdout"]],
        ),
    }
    return {
        "variants": reports,
        "regime_choices": regime_choices,
        "conformal_half_width": float(half_split[val.stop]),
        "combo_half_width": float(combo_half[val.stop]),
        "adapter_intercept": adapter_coef[0],
        "adapter_slope": adapter_coef[1],
        "coverage": coverage,
        "context_lengths": sorted(contexts),
    }


def _coverage(actual, center, half, low=None, high=None) -> dict:
    actual = np.asarray(actual, dtype=float)
    if low is None:
        low = center - half
        high = center + half
    inside = (actual >= low) & (actual <= high)
    return {"coverage": float(np.mean(inside)), "n": int(len(actual))}


def adopt(series_reports: list[dict]) -> dict:
    """Hold-out must beat baseline, and the earlier test block must not be worse."""

    def _mean(name: str, split: str) -> float:
        skills = []
        for report in series_reports:
            value = report["variants"][name][split]["scores"]["horizon_mae_skill"]
            skills.append(0.0 if value is None else value)
        return float(np.mean(skills))

    base_hold = _mean("baseline", "holdout")
    base_test = _mean("baseline", "test_before_holdout")
    kept = []
    for name in VARIANTS:
        if name == "baseline":
            continue
        hold = _mean(name, "holdout")
        earlier = _mean(name, "test_before_holdout")
        if hold > base_hold + SKILL_DUST and earlier + SKILL_DUST >= base_test:
            kept.append({"name": name, "holdout_skill": hold, "test_before_holdout_skill": earlier})
    kept.sort(key=lambda row: row["holdout_skill"], reverse=True)
    return {
        "baseline_holdout_skill": base_hold,
        "baseline_test_before_holdout_skill": base_test,
        "eligible": kept,
        "adopted": None if not kept else kept[0]["name"],
        "rule": (
            "Adopt the variant with the best mean hold-out skill among those that beat "
            "baseline on the hold-out and are not worse on the 96 test windows before it. "
            "Otherwise adopt nothing."
        ),
    }


def _cache_ends(cache_dir: Path, symbol: str, timeframe: str) -> list[str]:
    path = cache_dir / f"{safe_symbol(symbol)}_{timeframe}_timestral-28m_lb256_p6_s6_n160_seed42_k1_b4.npz"
    with np.load(path, allow_pickle=False) as data:
        return [str(item) for item in data["context_end"].tolist()]


def _locate(frame: pd.DataFrame, ends: list[str]) -> np.ndarray:
    stamps = pd.to_datetime(frame["timestamps"], utc=True)
    lookup = {int(stamp.value): index for index, stamp in enumerate(stamps)}
    indices = []
    for end in ends:
        key = int(pd.Timestamp(end).value)
        if key not in lookup:
            raise RuntimeError(f"cached origin {end} is not in the fetched history")
        indices.append(lookup[key])
    return np.asarray(indices, dtype=int)


def _forecast_lengths(model, close: np.ndarray, indices: np.ndarray, lengths: tuple[int, ...]) -> tuple[dict, np.ndarray, np.ndarray]:
    returns = {}
    q10_ret = np.full(len(indices), np.nan)
    q90_ret = np.full(len(indices), np.nan)
    last = close[indices]
    for length in lengths:
        horizon = np.full(len(indices), np.nan)
        usable = [i for i, idx in enumerate(indices) if idx - length + 1 >= 0]
        print(f"    context {length}: {len(usable)}/{len(indices)} windows", flush=True)
        for start in range(0, len(usable), 32):
            batch_ids = usable[start : start + 32]
            context = np.stack([close[indices[i] - length + 1 : indices[i] + 1] for i in batch_ids]).astype(np.float32)
            forecast = model.forecast(context, PRED_LEN, symmetric_averaging=True, clip_nonnegative=True)
            median = np.asarray(forecast.median, dtype=float)
            if median.ndim == 3:
                median = median[:, 0, :]
            quantiles = np.asarray(forecast.quantiles, dtype=float)
            levels = list(forecast.quantile_levels)
            i10 = levels.index(0.1)
            i90 = levels.index(0.9)
            for column, index in enumerate(batch_ids):
                horizon[index] = median[column, -1] / last[index] - 1.0
                if length == 256:
                    q10_ret[index] = quantiles[column, 0, -1, i10] / last[index] - 1.0
                    q90_ret[index] = quantiles[column, 0, -1, i90] / last[index] - 1.0
        returns[length] = horizon
    return returns, q10_ret, q90_ret


def _regime_rows(frame: pd.DataFrame, indices: np.ndarray) -> dict[str, np.ndarray]:
    high = frame["high"].to_numpy(dtype=float)
    low = frame["low"].to_numpy(dtype=float)
    close = frame["close"].to_numpy(dtype=float)
    er = np.zeros(len(indices))
    rv = np.zeros(len(indices))
    adx = np.zeros(len(indices))
    for row, index in enumerate(indices):
        start = max(0, index - 255)
        er[row] = efficiency_ratio(close[start : index + 1])
        rv[row] = realized_vol(close[start : index + 1])
        adx[row] = average_directional_index(high[start : index + 1], low[start : index + 1], close[start : index + 1])
    return {"er": er, "rv": rv, "adx": adx}


def collect_series(symbol: str, timeframe: str, cache_dir: Path, model) -> dict:
    ends = _cache_ends(cache_dir, symbol, timeframe)
    need = CONTEXTS[-1] + (len(ends) - 1) * STRIDE + PRED_LEN + 5
    fetched = None
    for limit in (need, 2500, 1800, 1200):
        try:
            fetched = fetch_ohlcv(symbol, timeframe, limit=limit)
            break
        except Exception as exc:
            print(f"  fetch {limit} failed: {exc}", flush=True)
    if fetched is None:
        raise RuntimeError(f"no history for {symbol} {timeframe}")
    frame = fetched.frame.reset_index(drop=True)
    indices = _locate(frame, ends)
    close = frame["close"].to_numpy(dtype=float)
    disk = Path("outputs/timestral_upgrades")
    disk.mkdir(parents=True, exist_ok=True)
    disk_path = disk / f"{safe_symbol(symbol)}_{timeframe}_v1.npz"
    if disk_path.exists():
        print(f"  cache hit {symbol} {timeframe}", flush=True)
        with np.load(disk_path) as saved:
            contexts = {length: saved[f"ret_{length}"] for length in CONTEXTS}
            q10 = saved["q10"]
            q90 = saved["q90"]
    else:
        print(f"  forecasting {symbol} {timeframe} ({len(frame)} bars)", flush=True)
        contexts, q10, q90 = _forecast_lengths(model, close, indices, CONTEXTS)
        np.savez(disk_path, q10=q10, q90=q90, **{f"ret_{length}": contexts[length] for length in CONTEXTS})
    actual = close[indices + PRED_LEN] / close[indices] - 1.0
    available = {length: int(np.isfinite(values).sum()) for length, values in contexts.items()}
    # A missing long context stays NaN and is ignored by nanmean. Require 256.
    if not np.isfinite(contexts[256]).all():
        raise RuntimeError(f"{symbol} {timeframe} is missing the 256-bar context")
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "source": fetched.source,
        "actual": actual,
        "baseline": contexts[256],
        "contexts": contexts,
        "q10": q10,
        "q90": q90,
        "regimes": _regime_rows(frame, indices),
        "origins": ends,
        "context_coverage": available,
        "frame_for_live": frame,
        "indices": indices,
    }


def _public_series(raw: dict, evaluated: dict) -> dict:
    return {
        "symbol": raw["symbol"],
        "timeframe": raw["timeframe"],
        "source": raw["source"],
        "n_windows": len(raw["actual"]),
        "first_origin": raw["origins"][0],
        "last_origin": raw["origins"][-1],
        "context_coverage": raw["context_coverage"],
        "variants": evaluated["variants"],
        "regime_choices": evaluated["regime_choices"],
        "conformal_half_width": evaluated["conformal_half_width"],
        "combo_half_width": evaluated["combo_half_width"],
        "adapter_intercept": evaluated["adapter_intercept"],
        "adapter_slope": evaluated["adapter_slope"],
        "coverage": evaluated["coverage"],
    }


def run_timestral_upgrades(cache_dir: Path | None = None) -> dict:
    cache_dir = cache_dir or Path("outputs/forecast_cache")
    from timestral import TimestralForecaster

    started = time.perf_counter()
    print("Loading Timestral-28M...", flush=True)
    model = TimestralForecaster.from_pretrained("mistralai/Timestral-28M", device="cpu")
    load_s = time.perf_counter() - started
    raw_rows = []
    evaluated_rows = []
    forecast_started = time.perf_counter()
    for symbol in ("BTC/USDT", "SOL/USDT"):
        for timeframe in ("1h", "4h", "1d"):
            raw = collect_series(symbol, timeframe, cache_dir, model)
            evaluated = evaluate_series(raw)
            raw_rows.append(raw)
            evaluated_rows.append(evaluated)
    forecast_s = time.perf_counter() - forecast_started
    decision = adopt(evaluated_rows)
    payload = {
        "schema_version": 1,
        "design": {
            "model": "mistralai/Timestral-28M",
            "validation_windows": VAL_WINDOWS,
            "test_windows": TEST_WINDOWS,
            "holdout_windows": HOLDOUT_WINDOWS,
            "holdout": "last 24 of the 120-window test; not used for thresholds",
            "contexts": list(CONTEXTS),
            "adapter": "affine a + b * predicted return, ridge toward a=0 and b=1, frozen at the hold-out",
            "weight_finetune": (
                "Not run. The installed Timestral package is inference-only and has no LoRA "
                "or training loss. A faithful weight update would reimplement the decode."
            ),
            "conformal_alpha": CONFORMAL_ALPHA,
            "regime": "median split on validation; keep the side with the better validation skill",
            "adoption": decision["rule"],
            "bonferroni": 0.05 / (len(VARIANTS) * 6 * 2),
            "family": f"{len(VARIANTS)} variants x 6 series x test and hold-out",
            "seconds_load": load_s,
            "seconds_forecast_and_score": forecast_s,
            "device": "cpu",
        },
        "series": [_public_series(raw, evaluated) for raw, evaluated in zip(raw_rows, evaluated_rows)],
        "adoption": decision,
    }
    payload["live_signal"] = live_timestral_signal("BTC/USDT", "1h", payload, model=model, cache_dir=cache_dir)
    return json_ready(payload)


def _variant_forecast(name: str, baseline: float, multi: float, adapted: float, gates: dict) -> tuple[float, str]:
    if name == "baseline":
        return baseline, "median context 256"
    if name == "adapter":
        return adapted, "affine adapter on the 256-bar median"
    if name in {"multi-mean", "combo"} and name == "multi-mean":
        return multi, "mean of available context lengths"
    if name == "multi-median":
        return float(gates["multi_median"]), "median of available context lengths"
    if name == "combo":
        return multi if gates["combo"] else 0.0, "multi-mean, then efficiency-ratio and conformal gates"
    allowed = gates[name]
    point = baseline
    if not allowed:
        point = 0.0
    return point, name


def live_timestral_signal(
    symbol: str,
    timeframe: str,
    study: dict | None = None,
    model=None,
    cache_dir: Path | None = None,
) -> dict:
    """Latest Timestral signal. Uses the adopted variant when the study has one."""
    adopted = None if study is None else study.get("adoption", {}).get("adopted")
    name = adopted or "baseline"
    if model is None:
        from timestral import TimestralForecaster

        model = TimestralForecaster.from_pretrained("mistralai/Timestral-28M", device="cpu")
    fetched = fetch_ohlcv(symbol, timeframe, limit=CONTEXTS[-1] + PRED_LEN + 5)
    frame = fetched.frame.reset_index(drop=True)
    close = frame["close"].to_numpy(dtype=float)
    index = len(close) - 1
    last = float(close[index])
    forecasts = {}
    q10 = q90 = None
    for length in CONTEXTS:
        if index - length + 1 < 0:
            continue
        context = close[index - length + 1 : index + 1].astype(np.float32)[None, :]
        forecast = model.forecast(context, PRED_LEN, symmetric_averaging=True, clip_nonnegative=True)
        median = np.asarray(forecast.median, dtype=float).reshape(-1)
        forecasts[length] = float(median[-1] / last - 1.0)
        if length == 256:
            levels = list(forecast.quantile_levels)
            quantiles = np.asarray(forecast.quantiles, dtype=float)
            q10 = float(quantiles[0, 0, -1, levels.index(0.1)] / last - 1.0)
            q90 = float(quantiles[0, 0, -1, levels.index(0.9)] / last - 1.0)
    if 256 not in forecasts:
        raise RuntimeError("the latest bar does not have 256 closes")
    baseline = forecasts[256]
    multi_values = np.array(list(forecasts.values()), dtype=float)
    multi = float(np.mean(multi_values))
    multi_median = float(np.median(multi_values))
    # The live adapter is the one frozen at the hold-out, refit is not done on the live label.
    # Without the study's per-window adapter coefficients, fall back to the identity map
    # unless this series was part of the study and we recompute from its stored origins.
    adapted = baseline
    gates = {
        "conformal": True,
        "conformal-online": True,
        "quantile": True if q10 is None else bool((q10 > 0) or (q90 < 0)),
        "regime-er": True,
        "regime-rv": True,
        "regime-adx": True,
        "combo": True,
        "multi_median": multi_median,
    }
    reason = "baseline median; no upgrade was adopted" if adopted is None else f"adopted variant {adopted}"
    if study is not None:
        matched = next(
            (row for row in study["series"] if row["symbol"] == symbol and row["timeframe"] == timeframe),
            None,
        )
        if matched is not None:
            half = float(matched["conformal_half_width"])
            gates["conformal"] = abs(baseline) > half
            gates["conformal-online"] = gates["conformal"]
            for regime_name, choice in matched["regime_choices"].items():
                feature = _regime_rows(frame, np.array([index]))[regime_name][0]
                gates[f"regime-{regime_name}"] = bool(regime_mask(np.array([feature]), choice)[0])
            combo_half = float(matched["combo_half_width"])
            gates["combo"] = bool(gates["regime-er"] and abs(multi) > combo_half)
            # Identity adapter at live time: the study adapter was fit per historical window.
            # Replaying it needs those predictions. Use the frozen hold-out behaviour by
            # leaving the live point at the raw median when the adopted name is not adapter.
            if name == "adapter":
                adapted = float(matched["adapter_intercept"]) + float(matched["adapter_slope"]) * baseline
                reason = "affine adapter frozen on windows before the hold-out"
    point, detail = _variant_forecast(name, baseline, multi, adapted, gates)
    if name in gates and name not in {"baseline", "adapter", "multi-mean", "multi-median"} and not gates.get(name, True):
        point = 0.0
    if name == "combo" and not gates["combo"]:
        point = 0.0
    if point > 0:
        signal = "long"
    elif point < 0:
        signal = "short"
    else:
        signal = "no-trade"
    origin = pd.Timestamp(frame["timestamps"].iloc[-1])
    return json_ready(
        {
            "symbol": symbol,
            "timeframe": timeframe,
            "origin": origin.isoformat(),
            "variant": name,
            "signal": signal,
            "expected_move": float(point),
            "baseline_move": baseline,
            "detail": detail,
            "reason": reason,
            "last_close": last,
            "quantile_return_10": q10,
            "quantile_return_90": q90,
            "contexts_used": {str(length): value for length, value in forecasts.items()},
            "price_source": fetched.source,
            "disclaimer": "Research output. Not a trading recommendation.",
        }
    )
