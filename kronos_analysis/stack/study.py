"""Build the stacked forecast from cached base models and lagged context.

Base-model paths come from the walk-forward cache. Regime, funding, attention,
and headline features are joined only when their publication time is already
in the past. The meta-learner itself is the ridge in ``meta.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from kronos_analysis.data import attach_funding, fetch_ohlcv, fetch_perpetual_funding
from kronos_analysis.forecasting.runner import json_ready
from kronos_analysis.stack.meta import (
    COVERAGE_FRACTIONS,
    MIN_TRAIN,
    N_HOLDOUT,
    N_TEST,
    confidence_and_band,
    coverage_curve,
    highest_supported_threshold,
    interval_report,
    score_returns,
    walk_forward_predict,
)
from kronos_analysis.stack.news import (
    LIVE_RSS,
    PAID_SOURCES,
    PRIMARY_SENTIMENT,
    SentimentScorer,
    asof_last,
    available_paid_sources,
    fetch_fear_greed,
    fetch_gdelt_headlines,
    fetch_hn_headlines,
    fetch_okx_series,
    fetch_rss_headlines,
    fetch_wikipedia_views,
    headlines_before,
)
from kronos_analysis.timeframes import safe_symbol

BASE_MODELS = (
    "kronos-small",
    "timestral-28m",
    "tirex-2",
    "chronos-2",
    "t0-gamma",
    "timesfm-3",
    "toto-4m",
    "flat",
    "momentum",
)
FOUNDATION = tuple(name for name in BASE_MODELS if name not in {"flat", "momentum"})
CACHE_SUFFIX = "_lb256_p6_s6_n160_seed42_k1_b4.npz"
LOOKBACK = 256
PRED_LEN = 6
DAY = pd.Timedelta(days=1)
WIKI = {"BTC": "Bitcoin", "SOL": "Solana_(blockchain)"}


def _cache_path(cache_dir: Path, symbol: str, timeframe: str, model: str) -> Path:
    return cache_dir / f"{safe_symbol(symbol)}_{timeframe}_{model}{CACHE_SUFFIX}"


def load_cached_predictions(cache_dir: Path, symbol: str, timeframe: str) -> tuple[list[str], dict[str, np.ndarray]]:
    ends = None
    predictions = {}
    for model in BASE_MODELS:
        path = _cache_path(cache_dir, symbol, timeframe, model)
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as data:
            these = [str(item) for item in data["context_end"].tolist()]
            if ends is None:
                ends = these
            elif these != ends:
                raise RuntimeError(f"{model} windows do not match {BASE_MODELS[0]}")
            predictions[model] = np.asarray(data["pred"], dtype=float)
    return ends, predictions


def _log_returns(close: np.ndarray) -> np.ndarray:
    clipped = np.clip(close, 1e-12, None)
    return np.diff(np.log(clipped))


def _ewma_std(returns: np.ndarray, lam: float = 0.94) -> float:
    if len(returns) == 0:
        return float("nan")
    variance = float(np.var(returns[: min(20, len(returns))]))
    for value in returns:
        variance = lam * variance + (1.0 - lam) * float(value) ** 2
    return float(np.sqrt(max(variance, 0.0)))


def regime_features(close: np.ndarray, volume: np.ndarray) -> dict[str, float]:
    returns = _log_returns(close)
    window = returns[-24:] if len(returns) else returns
    realized = float(np.std(window)) if len(window) else float("nan")
    trend = float(close[-1] / close[-25] - 1.0) if len(close) > 25 else float("nan")
    vol_base = float(np.mean(volume[-24:])) if len(volume) else float("nan")
    vol_change = float(volume[-1] / vol_base - 1.0) if vol_base else float("nan")
    return {
        "rv24": realized,
        "trend24": trend,
        "volume_change": vol_change,
        "baseline_std": realized * np.sqrt(PRED_LEN) if np.isfinite(realized) else float("nan"),
        "ewma_std": _ewma_std(returns) * np.sqrt(PRED_LEN),
    }


def sentiment_aggregates(scores: dict[str, np.ndarray]) -> dict[str, float]:
    """Mean signed score per model, plus an average across models that scored."""
    features = {}
    columns = []
    for name, values in scores.items():
        if len(values) == 0:
            features[f"sent_{name}"] = float("nan")
            features[f"news_n_{name}"] = 0.0
            continue
        features[f"sent_{name}"] = float(np.mean(values))
        features[f"news_n_{name}"] = float(len(values))
        columns.append(values)
    if columns:
        # Align by headline order; each model scored the same titles.
        stacked = np.column_stack(columns)
        features["sent_average"] = float(np.mean(stacked))
        features["news_n"] = float(stacked.shape[0])
    else:
        features["sent_average"] = float("nan")
        features["news_n"] = 0.0
    return features


def build_windows(symbol: str, timeframe: str, cache_dir: Path, context: dict) -> list[dict]:
    ends, predictions = load_cached_predictions(cache_dir, symbol, timeframe)
    need = LOOKBACK + (len(ends) + 8) * PRED_LEN
    fetched = fetch_ohlcv(symbol, timeframe, limit=max(need, 1500))
    frame = fetched.frame.reset_index(drop=True)
    base = symbol.split("/")[0]
    try:
        funding, funding_source = fetch_perpetual_funding(base, frame["timestamps"].iloc[0], frame["timestamps"].iloc[-1])
    except Exception as exc:
        funding, funding_source = pd.DataFrame(columns=["timestamps", "funding_rate"]), f"unavailable: {exc}"
    frame = attach_funding(frame, funding)
    stamps = pd.to_datetime(frame["timestamps"], utc=True)
    lookup = {stamp.isoformat(): index for index, stamp in enumerate(stamps)}
    close = frame["close"].to_numpy(dtype=float)
    volume = frame["volume"].to_numpy(dtype=float)
    windows = []
    for row, origin in enumerate(ends):
        index = lookup.get(origin)
        if index is None or index + PRED_LEN >= len(close):
            raise RuntimeError(f"{symbol} {timeframe} is missing bars at {origin}")
        last = float(close[index])
        actual = float(close[index + PRED_LEN] / last - 1.0)
        origin_time = stamps[index]
        base_returns = {
            model: float(predictions[model][row, -1] / last - 1.0) for model in BASE_MODELS
        }
        regime = regime_features(close[: index + 1], volume[: index + 1])
        regime["funding"] = _funding_asof(frame, origin_time)
        news = _news_features(symbol, timeframe, origin_time, context)
        windows.append(
            {
                "origin": origin,
                "last": last,
                "actual_return": actual,
                "base_returns": base_returns,
                "regime": regime,
                "news": news,
            }
        )
    windows[0]["funding_source"] = funding_source
    windows[0]["price_source"] = fetched.source
    _add_changes(windows)
    return windows


def _funding_asof(frame: pd.DataFrame, origin: pd.Timestamp) -> float:
    if "funding_rate" not in frame.columns:
        return float("nan")
    table = pd.DataFrame(
        {
            "published": pd.to_datetime(frame["timestamps"], utc=True),
            "funding_rate": frame["funding_rate"].to_numpy(dtype=float),
        }
    )
    from kronos_analysis.stack.news import asof_last

    return asof_last(origin, table, "funding_rate", pd.Timedelta(0))


def _add_changes(windows: list[dict]) -> None:
    """Sentiment change and a news-count spike, using only earlier windows."""
    for index, window in enumerate(windows):
        news = window["news"]
        history = [item["news"].get("news_n", 0.0) for item in windows[max(0, index - 6) : index]]
        base = float(np.mean(history)) if history else float("nan")
        news["news_spike"] = (
            float(news.get("news_n", 0.0) / base - 1.0) if index and base else float("nan")
        )
        for key, current in list(news.items()):
            if not key.startswith("sent_") or key.startswith("sent_change"):
                continue
            model = key.removeprefix("sent_")
            column = "sent_change" if model == "average" else f"sent_change_{model}"
            if index == 0:
                news[column] = float("nan")
                continue
            previous = windows[index - 1]["news"].get(key, float("nan"))
            news[column] = (
                float(current - previous) if np.isfinite(current) and np.isfinite(previous) else float("nan")
            )


def _news_features(symbol: str, timeframe: str, origin: pd.Timestamp, context: dict) -> dict:
    asset = symbol.split("/")[0]
    features = {}
    fear = context.get("fear")
    features["fear_greed"] = asof_last(origin, fear, "fear_greed", DAY) if fear is not None else float("nan")
    wiki = context.get("wiki", {}).get(asset)
    # Wikipedia and OKX rows are already stamped at the time the daily total is knowable.
    current_views = asof_last(origin, wiki, "wiki_views", pd.Timedelta(0)) if wiki is not None else float("nan")
    previous_views = (
        asof_last(origin - pd.Timedelta(days=7), wiki, "wiki_views", pd.Timedelta(0)) if wiki is not None else float("nan")
    )
    features["wiki_views"] = current_views
    features["wiki_change"] = (
        current_views / previous_views - 1.0
        if np.isfinite(current_views) and previous_views not in (0, None) and np.isfinite(previous_views)
        else float("nan")
    )
    oi = context.get("oi", {}).get(asset)
    lsr = context.get("lsr", {}).get(asset)
    current_oi = asof_last(origin, oi, "value", pd.Timedelta(0)) if oi is not None else float("nan")
    previous_oi = (
        asof_last(origin - pd.Timedelta(days=7), oi, "value", pd.Timedelta(0)) if oi is not None else float("nan")
    )
    features["open_interest"] = current_oi
    features["oi_change"] = (
        current_oi / previous_oi - 1.0
        if np.isfinite(current_oi) and previous_oi not in (0, None) and np.isfinite(previous_oi)
        else float("nan")
    )
    features["long_short"] = asof_last(origin, lsr, "value", pd.Timedelta(0)) if lsr is not None else float("nan")
    headlines = context.get("headlines", {}).get(asset)
    scores = context.get("scores", {}).get(asset, {})
    lookback = {"1h": pd.Timedelta(hours=72), "4h": pd.Timedelta(days=7), "1d": pd.Timedelta(days=14)}.get(
        timeframe, pd.Timedelta(days=7)
    )
    recent = headlines_before(origin, headlines, lookback)
    if recent is None or len(recent) == 0 or not scores:
        for name in list(scores) + ["average"]:
            features[f"sent_{name}"] = float("nan")
        features["news_n"] = 0.0
        return features
    positions = recent.index.to_numpy()
    for name, values in scores.items():
        if len(values) != len(headlines):
            features[f"sent_{name}"] = float("nan")
            continue
        # scores were computed in headline-frame order.
        chosen = headlines.index.get_indexer(recent.index)
        features[f"sent_{name}"] = float(np.mean(values[chosen])) if len(chosen) else float("nan")
    present = [features[f"sent_{name}"] for name in scores if np.isfinite(features.get(f"sent_{name}", np.nan))]
    features["sent_average"] = float(np.mean(present)) if present else float("nan")
    features["news_n"] = float(len(recent))
    del positions
    return features


def feature_matrix(windows: list[dict], columns: list[str]) -> np.ndarray:
    rows = []
    for index, window in enumerate(windows):
        values = []
        for column in columns:
            if column == "dispersion":
                values.append(float(np.std([window["base_returns"][model] for model in FOUNDATION])))
            elif column.startswith("pred_"):
                values.append(window["base_returns"][column.removeprefix("pred_")])
            elif column.startswith("lag_err_"):
                model = column.removeprefix("lag_err_")
                if index == 0:
                    values.append(float("nan"))
                else:
                    previous = windows[index - 1]
                    values.append(abs(previous["base_returns"][model] - previous["actual_return"]))
            elif column in window["regime"]:
                values.append(window["regime"][column])
            elif column.startswith("x_"):
                values.append(window.get("x", {}).get(column, float("nan")))
            else:
                values.append(window["news"].get(column, float("nan")))
        rows.append(values)
    return np.asarray(rows, dtype=float)


def price_columns() -> list[str]:
    columns = [f"pred_{model}" for model in BASE_MODELS]
    columns.append("dispersion")
    columns += ["rv24", "trend24", "volume_change", "funding"]
    columns += [f"lag_err_{model}" for model in BASE_MODELS]
    return columns


def news_columns(sentiment: str) -> list[str]:
    change = "sent_change" if sentiment in {"average", PRIMARY_SENTIMENT} else f"sent_change_{sentiment}"
    return [
        "fear_greed",
        "wiki_change",
        "open_interest",
        "oi_change",
        "long_short",
        f"sent_{sentiment}",
        change,
        "news_n",
        "news_spike",
    ]


def _slice_metrics(windows, mean, band, sl):
    last = np.array([window["last"] for window in windows])[sl]
    actual = np.array([window["actual_return"] for window in windows])[sl]
    predicted = mean[sl]
    scored = score_returns(last, predicted, actual)
    band_report = interval_report(
        predicted,
        band["lower"][sl],
        band["upper"][sl],
        actual,
        np.array([window["regime"]["baseline_std"] for window in windows])[sl],
    )
    curve = coverage_curve(band["confidence"][sl], predicted, actual)
    return {
        "scores": scored,
        "interval": band_report,
        "coverage_curve": curve,
        "highest_supported_fraction": highest_supported_threshold(curve),
        "approaches_80pct": _approaches_80(curve),
    }


def _approaches_80(curve: list[dict]) -> dict:
    eligible = [row for row in curve if row["n_signals"] >= 30 and row["horizon_direction_accuracy"] >= 0.80]
    return {
        "any_fraction_at_least_80pct_with_30_signals": bool(eligible),
        "best_eligible_fraction": None if not eligible else min(row["fraction"] for row in eligible),
    }


def evaluate_feature_set(
    windows: list[dict],
    columns: list[str],
    min_train: int = MIN_TRAIN,
    n_test: int = N_TEST,
    n_holdout: int = N_HOLDOUT,
) -> dict:
    features = feature_matrix(windows, columns)
    returns = np.array([window["actual_return"] for window in windows])
    fitted = walk_forward_predict(
        features, returns, min_train=min_train, n_test=n_test, n_holdout=n_holdout
    )
    band = confidence_and_band(fitted["mean"], fitted["abs_move"])
    return {
        "columns": columns,
        "test": _slice_metrics(windows, fitted["mean"], band, fitted["test_slice"]),
        "holdout": _slice_metrics(windows, fitted["mean"], band, fitted["holdout_slice"]),
    }


def reference_forecasts(windows: list[dict], min_train: int = MIN_TRAIN, n_test: int = N_TEST) -> dict:
    """Timestral alone and the simple mean of the foundation models, same windows."""
    out = {}
    for name, series in {
        "timestral-28m": [window["base_returns"]["timestral-28m"] for window in windows],
        "simple_mean": [
            float(np.mean([window["base_returns"][model] for model in FOUNDATION])) for window in windows
        ],
    }.items():
        predicted = np.array(series, dtype=float)
        dummy_abs = np.full_like(predicted, np.nanmedian(np.abs(predicted)))
        band = confidence_and_band(predicted, np.maximum(np.abs(predicted), 1e-4))
        # References are not a stack; score the same test and hold-out slices.
        test = slice(min_train, min_train + n_test)
        hold = slice(min_train + n_test, None)
        out[name] = {
            "test": _slice_metrics(windows, predicted, band, test),
            "holdout": _slice_metrics(windows, predicted, band, hold),
        }
        del dummy_abs
    return out


def collect_context(symbols: list[str], origins: list[pd.Timestamp]) -> dict:
    start = min(origins) - pd.Timedelta(days=30)
    end = max(origins) + pd.Timedelta(days=2)
    print("Fetching fear & greed, Wikipedia, and OKX positioning...", flush=True)
    context = {
        "fear": _safe(fetch_fear_greed, "fear&greed"),
        "wiki": {},
        "oi": {},
        "lsr": {},
        "headlines": {},
        "scores": {},
        "sentiment_skipped": [],
        "notes": [],
        "intraday": True,
    }
    for asset, article in WIKI.items():
        context["wiki"][asset] = _safe(lambda article=article: fetch_wikipedia_views(article, start, end), f"wiki {asset}")
        inst = f"{asset}-USDT-SWAP"
        context["oi"][asset] = _safe(
            lambda inst=inst: fetch_okx_series("/api/v5/rubik/stat/contracts/open-interest-history", inst, 1),
            f"oi {asset}",
        )
        context["lsr"][asset] = _safe(
            lambda inst=inst: fetch_okx_series(
                "/api/v5/rubik/stat/contracts/long-short-account-ratio-contract", inst, 1
            ),
            f"lsr {asset}",
        )
    scorer = None
    queries = {"BTC": "bitcoin", "SOL": "solana"}
    for asset, query in queries.items():
        print(f"Hacker News headlines for {asset}...", flush=True)
        headlines = _safe(lambda query=query: fetch_hn_headlines(query, start, end), f"hn {asset}")
        gdelt = _safe(lambda query=query: fetch_gdelt_headlines(query, start, end, max_calls=4), f"gdelt {asset}")
        if gdelt is None:
            context["notes"].append(f"GDELT headlines for {asset} were not available (rate limit or request error).")
        elif len(gdelt):
            headlines = gdelt if headlines is None or len(headlines) == 0 else pd.concat([headlines, gdelt], ignore_index=True)
        context["headlines"][asset] = headlines
        if headlines is not None and len(headlines):
            headlines = headlines.sort_values("published").drop_duplicates("title").reset_index(drop=True)
            context["headlines"][asset] = headlines
            if scorer is None:
                print(f"Scoring {len(headlines)} {asset} headlines...", flush=True)
                scorer = SentimentScorer()
            else:
                print(f"Scoring {len(headlines)} {asset} headlines...", flush=True)
            context["scores"][asset] = scorer.score(headlines["title"].tolist())
            context["sentiment_skipped"] = scorer.skipped
        else:
            context["scores"][asset] = {}
            context["notes"].append(f"No historical headlines for {asset}. Sentiment features are missing.")
    context["notes"].append("Reddit search returned HTTP 403 without an API key, so it is not in the history.")
    context["notes"].append(
        "CryptoCompare/CoinDesk news now requires an API key. It is not called unless CRYPTOCOMPARE_API_KEY is set."
    )
    context["notes"].append("Google Trends has no stable keyless history here. Wikipedia pageviews are the attention series.")
    return context


def _safe(func, label: str):
    try:
        value = func()
        size = len(value) if value is not None else 0
        print(f"  {label}: {size}", flush=True)
        return value
    except Exception as exc:
        print(f"  {label} skipped: {exc}", flush=True)
        return None


def run_stack_study(cache_dir: Path | None = None) -> dict:
    cache_dir = cache_dir or Path("outputs/forecast_cache")
    series_specs = [(symbol, timeframe) for symbol in ("BTC/USDT", "SOL/USDT") for timeframe in ("1h", "4h", "1d")]
    # Origins from one cached series define the news span. Each series is joined on its own clock.
    sample_ends, _ = load_cached_predictions(cache_dir, "BTC/USDT", "1h")
    origins = list(pd.to_datetime(sample_ends, utc=True))
    # Daily windows start earlier; widen the fetch from the daily cache.
    daily_ends, _ = load_cached_predictions(cache_dir, "BTC/USDT", "1d")
    origins = list(pd.to_datetime(list(sample_ends) + list(daily_ends), utc=True))
    context = collect_context(["BTC", "SOL"], origins)
    payload_series = []
    for symbol, timeframe in series_specs:
        print(f"Stacking {symbol} {timeframe}", flush=True)
        windows = build_windows(symbol, timeframe, cache_dir, context)
        price = evaluate_feature_set(windows, price_columns())
        news_cols = price_columns() + [col for col in news_columns(PRIMARY_SENTIMENT)]
        news = evaluate_feature_set(windows, news_cols)
        ablations = {"price": price, "news": news}
        for sentiment in context.get("scores", {}).get(symbol.split("/")[0], {}):
            ablations[f"sentiment_{sentiment}"] = evaluate_feature_set(
                windows, price_columns() + news_columns(sentiment)
            )
        payload_series.append(
            {
                "symbol": symbol,
                "timeframe": timeframe,
                "n_windows": len(windows),
                "funding_source": windows[0].get("funding_source"),
                "price_source": windows[0].get("price_source"),
                "references": reference_forecasts(windows),
                "stacks": ablations,
                "headline_count": _headline_count(context, symbol),
            }
        )
    return json_ready(
        {
            "schema_version": 1,
            "design": {
                "meta_learner": "ridge",
                "alpha": 10.0,
                "min_train": MIN_TRAIN,
                "n_test": N_TEST,
                "n_holdout": N_HOLDOUT,
                "holdout": "last 24 windows, model frozen on everything before them",
                "abstain": "coverage curve at 100/50/25/10/5 percent; 50 percent was pre-specified and not tuned",
                "primary_sentiment": PRIMARY_SENTIMENT,
                "sentiment_models": list(SENTIMENT_MODELS_USED(context)),
                "sentiment_skipped": context.get("sentiment_skipped", []),
                "source_notes": context.get("notes", []),
                "fingpt": "FinGPT sentiment checkpoints are 7B-13B and were not run on CPU.",
                "timesfm_license": "TimesFM 3.0 weights are non-commercial.",
                "paid_sources_present": available_paid_sources(),
                "paid_sources": PAID_SOURCES,
                "selection_rule": (
                    "The headline news stack is the pre-specified average of sentiment models that load, "
                    "plus attention and positioning. Per-model ablations are reported and are not promoted "
                    "when one of them wins on the test or hold-out."
                ),
                "multiple_testing": (
                    "Raw binomial p-values are uncorrected. A Bonferroni line for the pre-listed curve is "
                    "0.05 / (6 series x 2 splits x 5 fractions x 2 stacks) = 0.05/120."
                ),
            },
            "series": payload_series,
        }
    )


def _headline_count(context: dict, symbol: str) -> int:
    frame = context.get("headlines", {}).get(symbol.split("/")[0])
    if frame is None:
        return 0
    return int(len(frame))


def SENTIMENT_MODELS_USED(context: dict) -> list[str]:
    names = []
    for scores in context.get("scores", {}).values():
        for name in scores:
            if name not in names:
                names.append(name)
    return names


def live_signal(symbol: str, timeframe: str, cache_dir: Path | None = None, device: str = "cpu") -> dict:
    """One combined signal for the latest closed candle.

    The ridge is fit on cached windows whose horizon has already finished.
    Latest headlines come from RSS plus whatever historical source loaded.
    """
    import gc

    from kronos_analysis.forecasting.registry import load_forecaster
    from kronos_analysis.stack.meta import fit_ridge, predict_ridge
    from kronos_analysis.timeframes import future_timestamps, timeframe_to_timedelta

    cache_dir = cache_dir or Path("outputs/forecast_cache")
    ends, _predictions = load_cached_predictions(cache_dir, symbol, timeframe)
    origins = list(pd.to_datetime(ends, utc=True))
    context = collect_context([symbol.split("/")[0]], origins)
    windows = build_windows(symbol, timeframe, cache_dir, context)
    from kronos_analysis.stack.external import (
        X_CHANGE_COLUMNS,
        apply_x_sentiment,
        glassnode_snapshot,
        x_features_for,
        x_sentiment_day,
    )

    base = symbol.split("/")[0]
    x_present = apply_x_sentiment(windows, base, timeframe)
    columns = price_columns() + news_columns(PRIMARY_SENTIMENT)
    x_used = False
    if x_present:
        covered = [window for window in windows if np.isfinite(window.get("x", {}).get("x_ms", np.nan))]
        if len(covered) >= MIN_TRAIN:
            windows = covered
            columns = columns + list(X_CHANGE_COLUMNS)
            x_used = True
    features = feature_matrix(windows, columns)
    returns = np.array([window["actual_return"] for window in windows], dtype=float)

    fetched = fetch_ohlcv(symbol, timeframe, limit=LOOKBACK + 80)
    frame = fetched.frame.reset_index(drop=True)
    try:
        funding, funding_source = fetch_perpetual_funding(base, frame["timestamps"].iloc[0], frame["timestamps"].iloc[-1])
    except Exception as exc:
        funding, funding_source = pd.DataFrame(columns=["timestamps", "funding_rate"]), f"unavailable: {exc}"
    frame = attach_funding(frame, funding)
    live = frame.iloc[-LOOKBACK:].reset_index(drop=True)
    live_origin = pd.Timestamp(live["timestamps"].iloc[-1])
    if live_origin.tzinfo is None:
        live_origin = live_origin.tz_localize("UTC")
    bar = timeframe_to_timedelta(timeframe)
    trainable = [
        index
        for index, window in enumerate(windows)
        if pd.Timestamp(window["origin"]) + PRED_LEN * bar <= live_origin
    ]
    if len(trainable) < MIN_TRAIN:
        raise RuntimeError(f"only {len(trainable)} finished windows; need {MIN_TRAIN}")
    train = np.asarray(trainable)
    mean_model = fit_ridge(features[train], returns[train])
    abs_model = fit_ridge(features[train], np.abs(returns[train]))
    trained_band = confidence_and_band(
        predict_ridge(mean_model, features[train]),
        np.maximum(predict_ridge(abs_model, features[train]), 1e-8),
    )
    threshold = float(np.median(trained_band["confidence"]))

    y_timestamps = future_timestamps(live_origin, timeframe, PRED_LEN, "crypto")
    base_returns = {}
    per_model = {}
    for name in BASE_MODELS:
        forecaster = load_forecaster(
            name,
            device,
            kronos_samples=1,
            seed=42,
            timesfm_horizon=max(64, PRED_LEN),
            timesfm_context=min(512, LOOKBACK),
        )
        try:
            forecast = forecaster.forecast_batch([live], PRED_LEN, [y_timestamps])[0]
        finally:
            forecaster.close()
            gc.collect()
        last = float(live["close"].iloc[-1])
        base_returns[name] = float(forecast.close[-1] / last - 1.0)
        per_model[name] = {"horizon_close": float(forecast.close[-1]), "horizon_return": base_returns[name]}

    news = _news_features(symbol, timeframe, live_origin, context)
    rss = fetch_rss_headlines(LIVE_RSS)
    rss = headlines_before(live_origin, rss, pd.Timedelta(hours=72))
    if rss is not None and len(rss):
        scorer = SentimentScorer()
        scored = scorer.score(rss["title"].tolist())
        aggregates = sentiment_aggregates(scored)
        context_skipped = list(context.get("sentiment_skipped", [])) + scorer.skipped
        historical_n = float(news.get("news_n") or 0.0)
        rss_n = float(aggregates.get("news_n") or 0.0)
        if rss_n:
            for key, value in aggregates.items():
                if not key.startswith("sent_"):
                    continue
                old = news.get(key, float("nan"))
                if np.isfinite(old) and historical_n:
                    news[key] = float((old * historical_n + value * rss_n) / (historical_n + rss_n))
                else:
                    news[key] = value
            news["news_n"] = historical_n + rss_n
    else:
        context_skipped = list(context.get("sentiment_skipped", []))

    previous = windows[int(train[-1])]
    news["sent_change"] = _delta(news.get("sent_average"), previous["news"].get("sent_average"))
    previous_count = float(previous["news"].get("news_n") or 0.0)
    news["news_spike"] = (
        float(news.get("news_n", 0.0) / previous_count - 1.0) if previous_count else float("nan")
    )
    regime = regime_features(live["close"].to_numpy(dtype=float), live["volume"].to_numpy(dtype=float))
    regime["funding"] = _funding_asof(frame, live_origin)
    live_window = {
        "base_returns": base_returns,
        "regime": regime,
        "actual_return": float("nan"),
        "news": news,
        "x": x_features_for(base, timeframe, live_origin) if x_used else {},
    }
    vector = feature_matrix([previous, live_window], columns)[1:]
    # The lag-error columns read the previous window, which is what the slice above sets up.
    expected = float(predict_ridge(mean_model, vector)[0])
    abs_move = float(max(predict_ridge(abs_model, vector)[0], 1e-8))
    band = confidence_and_band(np.array([expected]), np.array([abs_move]))
    confidence = float(band["confidence"][0])
    abstain = confidence < threshold
    if abstain or expected == 0:
        signal = "no-trade"
    elif expected > 0:
        signal = "long"
    else:
        signal = "short"
    standardized = (np.where(np.isfinite(vector), vector, mean_model["center"]) - mean_model["center"]) / mean_model["scale"]
    contributions = {
        column: float(mean_model["coef"][index + 1] * standardized[0, index]) for index, column in enumerate(columns)
    }
    last = float(live["close"].iloc[-1])
    return json_ready(
        {
            "schema_version": 1,
            "symbol": symbol,
            "timeframe": timeframe,
            "origin": live_origin.isoformat(),
            "signal": signal,
            "abstain": abstain,
            "confidence": confidence,
            "confidence_threshold": threshold,
            "threshold_rule": "median in-sample confidence on finished cached windows; not tuned on a test label",
            "expected_move": expected,
            "predicted_range": {
                "lower_return": float(band["lower"][0]),
                "upper_return": float(band["upper"][0]),
                "lower_price": last * (1.0 + float(band["lower"][0])),
                "upper_price": last * (1.0 + float(band["upper"][0])),
            },
            "last_close": last,
            "per_model": per_model,
            "contributions": contributions,
            "price_source": fetched.source,
            "funding_source": funding_source,
            "sentiment_skipped": context_skipped,
            "x_sentiment": {
                "used": x_used,
                "file_present": x_present,
                "day": None if not x_used else str(x_sentiment_day(live_origin, timeframe).date()),
                "features": live_window.get("x") or None,
            },
            "glassnode": glassnode_snapshot(base, live_origin, timeframe),
            "disclaimer": "Research output. Not a trading recommendation.",
        }
    )


def _delta(current, previous) -> float:
    if current is None or previous is None:
        return float("nan")
    if not np.isfinite(current) or not np.isfinite(previous):
        return float("nan")
    return float(current - previous)
