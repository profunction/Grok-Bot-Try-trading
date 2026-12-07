"""Walk-forward comparison and a multi-model forecast.

Validation windows are the earliest origins. Ensemble weights see only those
actual closes. Test windows start later and are the numbers that get reported.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from kronos_analysis.data import attach_funding, fetch_ohlcv, fetch_perpetual_funding
from kronos_analysis.engine import resolve_device, set_seed
from kronos_analysis.forecasting.base import Forecaster
from kronos_analysis.forecasting.ensemble import (
    combine_paths,
    direction_of,
    fit_simplex_weights,
    vote_directions,
)
from kronos_analysis.forecasting.metrics import score_close_forecasts, score_signed_positions
from kronos_analysis.forecasting.registry import ENSEMBLE_EXCLUDED, expand_model_names, load_forecaster
from kronos_analysis.timeframes import future_timestamps, safe_symbol, walk_forward_slices


def max_windows(n_bars: int, lookback: int, pred_len: int, stride: int) -> int:
    if stride < 1 or lookback < 2 or pred_len < 1:
        raise ValueError("invalid walk-forward sizes")
    spare = n_bars - lookback - pred_len
    if spare < 0:
        return 0
    return 1 + spare // stride


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.floating):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _window_inputs(frame: pd.DataFrame, slices: list[tuple[int, int]], pred_len: int):
    histories = []
    futures = []
    lasts = []
    actuals = []
    ends = []
    for start, end in slices:
        history = frame.iloc[start:end].reset_index(drop=True)
        future = frame.iloc[end : end + pred_len].reset_index(drop=True)
        histories.append(history)
        futures.append(pd.Series(pd.to_datetime(future["timestamps"], utc=True)).reset_index(drop=True))
        lasts.append(float(history["close"].iloc[-1]))
        actuals.append(future["close"].to_numpy(dtype=float))
        ends.append(pd.Timestamp(history["timestamps"].iloc[-1]).tz_convert("UTC").isoformat())
    return histories, futures, np.asarray(lasts, dtype=float), np.stack(actuals), ends


def _cache_file(cache_dir: Path, key: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{key}.npz"


def _load_cached(path: Path, ends: list[str]) -> np.ndarray | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        cached_ends = [str(item) for item in data["context_end"].tolist()]
        if cached_ends != ends:
            return None
        return np.asarray(data["pred"], dtype=float)


def _save_cache(path: Path, pred: np.ndarray, ends: list[str]) -> None:
    np.savez_compressed(
        path,
        pred=np.asarray(pred, dtype=np.float64),
        context_end=np.asarray(ends),
    )


def run_forecaster_on_windows(
    forecaster: Forecaster,
    frame: pd.DataFrame,
    slices: list[tuple[int, int]],
    pred_len: int,
    cache_path: Path | None = None,
) -> np.ndarray:
    histories, futures, _lasts, _actuals, ends = _window_inputs(frame, slices, pred_len)
    if cache_path is not None:
        cached = _load_cached(cache_path, ends)
        if cached is not None and cached.shape == (len(slices), pred_len):
            print(f"  {forecaster.name}: cached {len(slices)} windows", flush=True)
            return cached
    forecasts = forecaster.forecast_all(histories, pred_len, futures)
    pred = np.stack([item.close for item in forecasts])
    if cache_path is not None:
        _save_cache(cache_path, pred, ends)
    return pred


def _series_plan(frame: pd.DataFrame, lookback: int, pred_len: int, stride: int, n_val: int, n_test: int):
    available = max_windows(len(frame), lookback, pred_len, stride)
    if available < n_val + 1:
        raise RuntimeError(
            f"only {available} windows fit in {len(frame)} bars; need more than {n_val} for a held-out test"
        )
    use_test = min(n_test, available - n_val)
    use = n_val + use_test
    # Keep the most recent `use` windows so the test block is the latest market.
    slices = walk_forward_slices(len(frame), lookback, pred_len, available, stride)[-use:]
    return slices, n_val, use_test


def compare_markets(args) -> dict:
    names = expand_model_names(args.models)
    device = resolve_device(args.device)
    if args.seed is not None:
        set_seed(args.seed)
    symbols = [item.strip() for item in args.symbols.split(",") if item.strip()]
    timeframes = [item.strip() for item in args.timeframes.split(",") if item.strip()]
    if not symbols or not timeframes:
        raise ValueError("symbols and timeframes must be non-empty")

    plans = []
    skipped = []
    for symbol in symbols:
        for timeframe in timeframes:
            need = args.lookback + (args.val_windows + args.windows - 1) * args.stride + args.pred_len
            print(f"Fetching {symbol} {timeframe} ({need} bars requested)...", flush=True)
            try:
                fetched = fetch_ohlcv(symbol, timeframe, limit=need, market=args.market, source=args.source)
            except Exception as exc:
                skipped.append(
                    {
                        "name": f"{symbol} {timeframe}",
                        "reason": f"data fetch failed: {exc}",
                    }
                )
                print(f"  skip series {symbol} {timeframe}: {exc}", flush=True)
                continue
            frame = fetched.frame.reset_index(drop=True)
            base = symbol.split("/")[0]
            try:
                funding, funding_source = fetch_perpetual_funding(
                    base, frame["timestamps"].iloc[0], frame["timestamps"].iloc[-1]
                )
            except Exception as exc:
                funding = None
                funding_source = f"unavailable: {exc}"
            frame = attach_funding(frame, funding if funding is not None else frame.iloc[0:0])
            slices, n_val, n_test = _series_plan(
                frame, args.lookback, args.pred_len, args.stride, args.val_windows, args.windows
            )
            histories, futures, lasts, actuals, ends = _window_inputs(frame, slices, args.pred_len)
            plans.append(
                {
                    "symbol": symbol,
                    "timeframe": fetched.timeframe,
                    "source": fetched.source,
                    "funding_source": funding_source,
                    "n_bars": int(len(frame)),
                    "slices": slices,
                    "n_val": n_val,
                    "n_test": n_test,
                    "lasts": lasts,
                    "actuals": actuals,
                    "ends": ends,
                    "frame": frame,
                }
            )
            print(
                f"  {symbol} {fetched.timeframe}: {len(frame)} bars, "
                f"{n_val} validation windows + {n_test} test windows",
                flush=True,
            )
    if not plans:
        raise RuntimeError("no series could be fetched")

    cache_dir = Path(args.cache_dir)
    predictions: dict[tuple[str, str], dict[str, np.ndarray]] = {
        (plan["symbol"], plan["timeframe"]): {} for plan in plans
    }
    failures = []
    loaded = []

    for name in names:
        print(f"Loading {name} on {device}...", flush=True)
        try:
            forecaster = load_forecaster(
                name,
                device,
                kronos_samples=args.kronos_samples,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=args.seed,
                kronos_batch_size=args.kronos_batch_size,
                chronos_batch_size=args.chronos_batch_size,
                timesfm_batch_size=args.timesfm_batch_size,
                timesfm_context=min(512, args.lookback),
                timesfm_horizon=max(64, args.pred_len),
            )
        except Exception as exc:
            print(f"  skip {name}: {exc}", flush=True)
            skipped.append({"name": name, "reason": str(exc)})
            continue
        loaded.append(name)
        try:
            for plan in plans:
                key = (
                    f"{safe_symbol(plan['symbol'])}_{plan['timeframe']}_{name}"
                    f"_lb{args.lookback}_p{args.pred_len}_s{args.stride}_n{len(plan['slices'])}"
                    f"_seed{args.seed}_k{args.kronos_samples}_b{args.kronos_batch_size}"
                )
                print(f"Forecasting {name} {plan['symbol']} {plan['timeframe']}", flush=True)
                try:
                    pred = run_forecaster_on_windows(
                        forecaster,
                        plan["frame"],
                        plan["slices"],
                        args.pred_len,
                        cache_path=_cache_file(cache_dir, key),
                    )
                except Exception as exc:
                    print(f"  failed {name} on {plan['symbol']} {plan['timeframe']}: {exc}", flush=True)
                    failures.append(
                        {
                            "name": name,
                            "symbol": plan["symbol"],
                            "timeframe": plan["timeframe"],
                            "reason": str(exc),
                        }
                    )
                    continue
                predictions[(plan["symbol"], plan["timeframe"])][name] = pred
        finally:
            forecaster.close()

    series_payloads = []
    for plan in plans:
        series_payloads.append(
            _score_series(
                plan,
                predictions[(plan["symbol"], plan["timeframe"])],
                fee_bps=args.fee_bps,
            )
        )

    n_tests = 0
    n_flagged = 0
    positive_skill = []
    for series in series_payloads:
        groups = dict(series["models"])
        groups.update({f"ensemble:{name}": metrics for name, metrics in series["ensemble"].items()})
        for name, metrics in groups.items():
            if metrics.get("binomial_p_value") is not None:
                n_tests += 1
                if metrics.get("distinguishable_from_50pct"):
                    n_flagged += 1
            skill = metrics.get("horizon_mae_skill")
            if skill is not None and skill > 1e-4:
                positive_skill.append(f"{series['symbol']} {series['timeframe']} {name} {skill:+.3f}")

    payload = {
        "schema_version": 1,
        "any_positive_horizon_skill": positive_skill,
        "n_direction_tests": n_tests,
        "n_distinguishable_from_50pct_uncorrected": n_flagged,
        "device": device,
        "protocol": {
            "symbols": symbols,
            "timeframes": timeframes,
            "lookback": args.lookback,
            "pred_len": args.pred_len,
            "stride": args.stride,
            "requested_test_windows": args.windows,
            "requested_val_windows": args.val_windows,
            "kronos_sample_count": args.kronos_samples,
            "fee_bps_round_trip": args.fee_bps,
            "fee_note": (
                f"{args.fee_bps} bps of notional is charged once per non-overlapping window "
                "when a position is open (entry and exit). Zero-fee compounded return is "
                "cumulative_return_gross."
            ),
            "weight_fit": (
                "Nonnegative weights summing to 1 minimize squared error of validation "
                "horizon closes. Test windows are later and are not used to fit weights. "
                "The flat baseline is scored on its own and is not an ensemble member."
            ),
            "direction_null": (
                "binomial_p_value is a two-sided test that non-flat calls match direction "
                "with probability 0.5. distinguishable_from_50pct requires that p-value "
                "below 0.05 and at least 30 calls. It is not corrected for the number of "
                "models and markets, and it is not the same as beating always-up or the flat price."
            ),
            "seed": args.seed,
        },
        "loaded_models": loaded,
        "skipped_models": skipped,
        "failures": failures,
        "series": series_payloads,
    }
    return json_ready(payload)


def _score_series(plan: dict, model_preds: dict[str, np.ndarray], fee_bps: float) -> dict:
    n_val = plan["n_val"]
    lasts = plan["lasts"]
    actuals = plan["actuals"]
    test_last = lasts[n_val:]
    test_actual = actuals[n_val:]
    members = [name for name in model_preds if name not in ENSEMBLE_EXCLUDED]
    scored = {}
    for name, pred in model_preds.items():
        scored[name] = score_close_forecasts(test_last, pred[n_val:], test_actual, fee_bps=fee_bps)

    ensemble = {}
    if members:
        stack = np.stack([model_preds[name] for name in members], axis=1)  # (windows, models, pred_len)
        val_horizon = np.column_stack([model_preds[name][:n_val, -1] for name in members])
        weights = fit_simplex_weights(val_horizon, actuals[:n_val, -1])
        weight_map = {name: float(weight) for name, weight in zip(members, weights)}
        for how in ("median", "mean", "weighted"):
            if how == "weighted":
                combined = combine_paths(stack, weights, "weighted")
            else:
                combined = combine_paths(stack, None, how)
            ensemble[how] = score_close_forecasts(test_last, combined[n_val:], test_actual, fee_bps=fee_bps)
            ensemble[how]["members"] = members
            if how == "weighted":
                ensemble[how]["weights"] = weight_map
        vote_all = vote_directions(lasts, np.column_stack([model_preds[name][:, -1] for name in members]))
        ensemble["vote"] = score_signed_positions(
            test_last,
            vote_all[n_val:],
            test_actual[:, -1],
            fee_bps=fee_bps,
        )
        ensemble["vote"]["members"] = members

    return {
        "symbol": plan["symbol"],
        "timeframe": plan["timeframe"],
        "source": plan["source"],
        "funding_source": plan["funding_source"],
        "n_bars": plan["n_bars"],
        "n_val": n_val,
        "n_test": plan["n_test"],
        "test_start": plan["ends"][n_val],
        "test_end": plan["ends"][-1],
        "models": scored,
        "ensemble": ensemble,
    }


def forecast_live(args) -> dict:
    """Forecast the next path with each requested model and combine them.

    Weights, when more than one model loads, are fit on the latest validation
    windows whose futures are already inside the fetched history. The live
    path starts after the last closed bar.
    """
    from kronos_analysis.forecasting.registry import expand_model_names

    names = expand_model_names(args.models)
    device = resolve_device(args.device)
    set_seed(args.seed)
    lookback = args.lookback
    pred_len = args.pred_len
    n_val = args.val_windows
    stride = pred_len
    need = lookback + (n_val - 1) * stride + pred_len + lookback
    fetched = fetch_ohlcv(args.symbol, args.timeframe, limit=max(need, lookback), market=args.market, source=args.source)
    frame = fetched.frame.reset_index(drop=True)
    if len(frame) < lookback:
        raise RuntimeError(f"need at least {lookback} bars, got {len(frame)}")
    live = frame.iloc[-lookback:].reset_index(drop=True)
    last_stamp = pd.Timestamp(live["timestamps"].iloc[-1])
    y_timestamps = future_timestamps(last_stamp, fetched.timeframe, pred_len, fetched.market)
    available = max_windows(len(frame), lookback, pred_len, stride)
    use_val = min(n_val, max(0, available - 1))
    val_slices = []
    if use_val >= 2 and len(names) > 1:
        val_slices = walk_forward_slices(len(frame), lookback, pred_len, available, stride)[-use_val:]

    per_model = {}
    skipped = []
    val_preds = {}
    for name in names:
        try:
            forecaster = load_forecaster(
                name,
                device,
                kronos_samples=args.samples if name.startswith("kronos") else 1,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=args.seed,
                timesfm_horizon=max(64, pred_len),
                timesfm_context=min(512, lookback),
            )
        except Exception as exc:
            skipped.append({"name": name, "reason": str(exc)})
            continue
        try:
            live_forecast = forecaster.forecast_batch([live], pred_len, [y_timestamps])[0]
            per_model[name] = live_forecast
            if val_slices:
                pred = run_forecaster_on_windows(forecaster, frame, val_slices, pred_len, cache_path=None)
                val_preds[name] = pred
        finally:
            forecaster.close()

    if not per_model:
        raise RuntimeError("no model produced a forecast: " + "; ".join(item["reason"] for item in skipped))

    members = [name for name in per_model if name not in ENSEMBLE_EXCLUDED]
    if not members:
        members = list(per_model)
    stack = np.stack([per_model[name].close for name in members], axis=0)
    median = combine_paths(stack, None, "median")
    mean = combine_paths(stack, None, "mean")
    weights = None
    weight_map = None
    weighted = median
    if len(members) > 1 and val_preds and all(name in val_preds for name in members):
        _hist, _fut, lasts, actuals, _ends = _window_inputs(frame, val_slices, pred_len)
        matrix = np.column_stack([val_preds[name][:, -1] for name in members])
        weights = fit_simplex_weights(matrix, actuals[:, -1])
        weight_map = {name: float(weight) for name, weight in zip(members, weights)}
        weighted = combine_paths(stack, weights, "weighted")
    last_close = float(live["close"].iloc[-1])
    votes = {}
    score = 0
    for name in members:
        direction = direction_of(last_close, float(per_model[name].close[-1]))
        votes[name] = direction
        score += {"up": 1, "down": -1, "flat": 0}[direction]
    if score > 0:
        vote = "up"
    elif score < 0:
        vote = "down"
    else:
        vote = "flat"

    def _signal(path: np.ndarray) -> dict:
        horizon = float(path[-1])
        return {
            "direction": direction_of(last_close, horizon),
            "expected_pct_change": (horizon - last_close) / last_close * 100.0,
            "horizon_close": horizon,
            "close": [float(item) for item in path],
        }

    payload = json_ready(
        {
            "symbol": fetched.symbol,
            "timeframe": fetched.timeframe,
            "source": fetched.source,
            "as_of": pd.Timestamp(last_stamp).tz_convert("UTC").isoformat(),
            "last_close": last_close,
            "market": fetched.market,
            "device": device,
            "pred_len": pred_len,
            "lookback": int(len(live)),
            "val_windows_used": len(val_slices),
            "models": {
                name: _signal(forecast.close)
                | {
                    "lower": None if forecast.lower is None else [float(item) for item in forecast.lower],
                    "upper": None if forecast.upper is None else [float(item) for item in forecast.upper],
                }
                for name, forecast in per_model.items()
            },
            "ensemble": {
                "median": _signal(median),
                "mean": _signal(mean),
                "weighted": _signal(weighted) | {"weights": weight_map},
                "vote": {"direction": vote, "votes": votes, "members": members},
            },
            "skipped_models": skipped,
        }
    )
    payload["history"] = live
    payload["timestamps"] = y_timestamps
    payload["paths"] = {name: forecast.close for name, forecast in per_model.items()}
    payload["paths"]["ensemble:median"] = median
    return payload
