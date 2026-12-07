"""Lagged X sentiment and the short Glassnode file.

X rows are the supplied daily file, not a live scrape. A row dated D is the
posts from that UTC day. It is not used on day D.

- Daily candles are stamped at 00:00 on their session date. The feature is
  the previous session, so the Nov 30 candle sees Nov 29.
- Hourly and 4h bars forward-fill only the last UTC day that has already
  ended. A bar at 22:00 on Nov 30 still sees Nov 29. A bar at 00:00 on Dec 1
  sees Nov 30.

The headline X features are day-to-day changes and a 14-day z-score. SOL's
level of ``pos`` drifts after October in this file; that is a sampling
artefact, so the primary stack does not use the raw level. Levels are still
scored as a separate column group and are not promoted if they look better
on the test set.

Glassnode history here is 30 days. It is a separate next-day check and a
labelled live snapshot. It is not a feature of the long walk-forward.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, pearsonr

from kronos_analysis.forecasting.runner import json_ready
from kronos_analysis.stack.study import (
    build_windows,
    collect_context,
    evaluate_feature_set,
    load_cached_predictions,
    news_columns,
    price_columns,
    reference_forecasts,
)
from kronos_analysis.stack.news import PRIMARY_SENTIMENT

X_Z_WINDOW = 14
# Locked from the row count, not from accuracy.
COVERAGE_FAMILY = "6 series x 2 splits x 5 fractions x 3 ridge stacks = 180"
GLASSNODE_FAMILY = "2 assets x 3 changes = 6"
GLASSNODE_COLUMNS = ("exchange_balance", "exchange_netflow", "long_liquidations_usd")

X_CHANGE_COLUMNS = (
    "x_ms_chg",
    "x_ews_chg",
    "x_rob_chg",
    "x_pos_chg",
    "x_ms_z14",
    "x_rob_z14",
    "x_n_chg",
)
X_LEVEL_COLUMNS = ("x_ms", "x_ews", "x_rob", "x_pos")


def external_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "external"


def x_sentiment_day(origin, timeframe: str) -> pd.Timestamp:
    """UTC date of the X row that is already public at this bar."""
    stamp = pd.Timestamp(origin)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    session = stamp.normalize()
    if timeframe == "1d":
        return session - pd.Timedelta(days=1)
    if stamp == session:
        return session - pd.Timedelta(days=1)
    return session - pd.Timedelta(days=1)


def load_x_sentiment(asset: str, root: Path | None = None) -> pd.DataFrame | None:
    path = (root or external_root()) / f"x_sentiment_{asset}.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    frame["day"] = pd.to_datetime("2026-" + frame["d"].astype(str), utc=True).dt.normalize()
    frame = frame.sort_values("day").drop_duplicates("day").reset_index(drop=True)
    featured = _x_feature_frame(frame)
    return featured


def _rolling_z(values: np.ndarray, window: int = X_Z_WINDOW) -> np.ndarray:
    out = np.full(len(values), np.nan)
    for index in range(len(values)):
        history = values[index - window + 1 : index + 1]
        if len(history) < window or not np.isfinite(history).all():
            continue
        scale = float(history.std())
        center = float(history.mean())
        out[index] = 0.0 if scale < 1e-12 else (values[index] - center) / scale
    return out


def _x_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for source, change in (
        ("ms", "x_ms_chg"),
        ("ews", "x_ews_chg"),
        ("rob", "x_rob_chg"),
        ("pos", "x_pos_chg"),
        ("n", "x_n_chg"),
    ):
        out[change] = out[source].diff()
    out["x_ms"] = out["ms"]
    out["x_ews"] = out["ews"]
    out["x_rob"] = out["rob"]
    out["x_pos"] = out["pos"]
    out["x_ms_z14"] = _rolling_z(out["ms"].to_numpy(dtype=float))
    out["x_rob_z14"] = _rolling_z(out["rob"].to_numpy(dtype=float))
    return out


def _empty_x() -> dict[str, float]:
    names = set(X_CHANGE_COLUMNS) | set(X_LEVEL_COLUMNS)
    return {name: float("nan") for name in names}


def x_features_for(asset: str, timeframe: str, origin, root: Path | None = None) -> dict[str, float]:
    frame = load_x_sentiment(asset, root)
    features = _empty_x()
    if frame is None or len(frame) == 0:
        return features
    day = x_sentiment_day(origin, timeframe)
    rows = frame.loc[frame["day"] == day]
    if len(rows) == 0:
        return features
    row = rows.iloc[-1]
    for name in features:
        features[name] = float(row[name])
    return features


def apply_x_sentiment(windows: list[dict], asset: str, timeframe: str, root: Path | None = None) -> bool:
    """Attach lagged X features. Returns whether the CSV was present."""
    frame = load_x_sentiment(asset, root)
    if frame is None:
        for window in windows:
            window["x"] = _empty_x()
        return False
    lookup = {pd.Timestamp(day): index for index, day in enumerate(frame["day"])}
    columns = list(_empty_x())
    for window in windows:
        day = x_sentiment_day(window["origin"], timeframe)
        index = lookup.get(pd.Timestamp(day))
        if index is None:
            window["x"] = _empty_x()
            continue
        row = frame.iloc[index]
        window["x"] = {name: float(row[name]) for name in columns}
    return True


def covered_split(n_rows: int) -> tuple[int, int, int]:
    """Burn-in, test, and frozen hold-out. Sizes depend only on the row count."""
    if n_rows >= 160:
        return 16, 120, n_rows - 136
    if n_rows >= 60:
        return 16, n_rows - 40, 24
    holdout = max(4, n_rows // 5)
    train = max(8, (n_rows - holdout) // 3)
    test = n_rows - train - holdout
    if train < 2 or test < 1 or holdout < 1:
        raise ValueError(f"only {n_rows} X-covered windows; too few to score")
    return train, test, holdout


def load_glassnode(asset: str, root: Path | None = None) -> pd.DataFrame | None:
    path = (root or external_root()) / f"glassnode_{asset}_daily.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"], utc=True).dt.normalize()
    return frame.sort_values("date").reset_index(drop=True)


def glassnode_next_day(asset: str, root: Path | None = None) -> dict:
    """Univariate next-day direction from three pre-listed changes.

    Row t's change predicts the close-to-close return from t to t+1.
    No coefficient is fit. n is about 29. This is not the long backtest.
    """
    frame = load_glassnode(asset, root)
    if frame is None or len(frame) < 3:
        return {"asset": asset, "available": False}
    close = frame["binance_close"].to_numpy(dtype=float)
    next_return = close[1:] / close[:-1] - 1.0
    rows = []
    for column in GLASSNODE_COLUMNS:
        change = frame[column].diff().to_numpy(dtype=float)
        # change[t] uses t and t-1. next_return[t] is close[t+1]/close[t]-1.
        # The overlapping index is 1 .. n-2.
        # change[t] is known at the close of day t. next_return[t] is the following close.
        feature = change[1 : len(close) - 1]
        target = next_return[1 : len(close) - 1]
        mask = np.isfinite(feature) & np.isfinite(target) & (feature != 0) & (target != 0)
        feature = feature[mask]
        target = target[mask]
        agree = np.sign(feature) == np.sign(target)
        n_calls = int(len(agree))
        n_correct = int(np.sum(agree))
        p_value = None if n_calls == 0 else float(binomtest(n_correct, n_calls, 0.5).pvalue)
        correlation = None
        correlation_p = None
        if n_calls >= 3:
            correlation, correlation_p = pearsonr(feature, target)
            correlation = float(correlation)
            correlation_p = float(correlation_p)
        rows.append(
            {
                "feature": f"{column}_change",
                "n": n_calls,
                "direction_accuracy": None if n_calls == 0 else float(np.mean(agree)),
                "binomial_p_value": p_value,
                "pearson_r": correlation,
                "pearson_p_value": correlation_p,
            }
        )
    crash = None
    day_text = frame["date"].dt.strftime("%Y-%m-%d")
    if asset == "BTC" and {"2026-12-02", "2026-12-05"} <= set(day_text):
        start = float(frame.loc[day_text == "2026-12-02", "binance_close"].iloc[0])
        end = float(frame.loc[day_text == "2026-12-05", "binance_close"].iloc[0])
        crash = {"from": "2026-12-02", "to": "2026-12-05", "close_return": end / start - 1.0}
    return {
        "asset": asset,
        "available": True,
        "n_file_rows": int(len(frame)),
        "first": str(frame["date"].iloc[0].date()),
        "last": str(frame["date"].iloc[-1].date()),
        "warning": (
            "About 29 next-day pairs, and only the last 30 days exist because the connector "
            "caps history. BTC's file includes the early-December crash. This is not a "
            "walk-forward and it is not mixed into the long ridge."
        ),
        "crash_window": crash,
        "tests": rows,
        "bonferroni": 0.05 / 6,
    }


def glassnode_snapshot(asset: str, origin, timeframe: str, root: Path | None = None) -> dict | None:
    """Latest on-chain row that is already public. Not a ridge input."""
    frame = load_glassnode(asset, root)
    if frame is None or len(frame) < 2:
        return None
    usable = x_sentiment_day(origin, timeframe)
    eligible = frame.loc[frame["date"] <= usable]
    if len(eligible) < 2:
        return None
    latest = eligible.iloc[-1]
    previous = eligible.iloc[-2]
    return {
        "used_in_ridge": False,
        "date": str(latest["date"].date()),
        "binance_close": float(latest["binance_close"]),
        "exchange_balance_change": float(latest["exchange_balance"] - previous["exchange_balance"]),
        "exchange_netflow_change": float(latest["exchange_netflow"] - previous["exchange_netflow"]),
        "long_liquidations_change": float(latest["long_liquidations_usd"] - previous["long_liquidations_usd"]),
        "warning": "30-day Glassnode file only. Shown beside the signal, not inside the trained stack.",
    }


def _windows_with_x(windows: list[dict]) -> list[dict]:
    return [window for window in windows if np.isfinite(window.get("x", {}).get("x_ms", np.nan))]


def run_x_study(cache_dir: Path | None = None, root: Path | None = None) -> dict:
    cache_dir = cache_dir or Path("outputs/forecast_cache")
    sample_ends, _ = load_cached_predictions(cache_dir, "BTC/USDT", "1h")
    daily_ends, _ = load_cached_predictions(cache_dir, "BTC/USDT", "1d")
    origins = list(pd.to_datetime(list(sample_ends) + list(daily_ends), utc=True))
    context = collect_context(["BTC", "SOL"], origins)
    series_payload = []
    for symbol in ("BTC/USDT", "SOL/USDT"):
        asset = symbol.split("/")[0]
        for timeframe in ("1h", "4h", "1d"):
            print(f"X stack {symbol} {timeframe}", flush=True)
            windows = build_windows(symbol, timeframe, cache_dir, context)
            present = apply_x_sentiment(windows, asset, timeframe, root)
            covered = _windows_with_x(windows)
            train, test, holdout = covered_split(len(covered))
            kwargs = {"min_train": train, "n_test": test, "n_holdout": holdout}
            price = evaluate_feature_set(covered, price_columns(), **kwargs)
            x_only = evaluate_feature_set(covered, price_columns() + list(X_CHANGE_COLUMNS), **kwargs)
            x_news = evaluate_feature_set(
                covered,
                price_columns() + list(X_CHANGE_COLUMNS) + news_columns(PRIMARY_SENTIMENT),
                **kwargs,
            )
            levels = evaluate_feature_set(covered, price_columns() + list(X_LEVEL_COLUMNS), **kwargs)
            series_payload.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "x_file_present": present,
                    "n_cached": len(windows),
                    "n_x_covered": len(covered),
                    "split": {"min_train": train, "n_test": test, "n_holdout": holdout},
                    "first_origin": covered[0]["origin"],
                    "last_origin": covered[-1]["origin"],
                    "references": reference_forecasts(covered, train, test),
                    "stacks": {
                        "price": price,
                        "x": x_only,
                        "x_news": x_news,
                        "x_levels": levels,
                    },
                }
            )
    return json_ready(
        {
            "schema_version": 1,
            "design": {
                "primary_x_features": list(X_CHANGE_COLUMNS),
                "level_features_are_a_side_report": list(X_LEVEL_COLUMNS),
                "z_window": X_Z_WINDOW,
                "why_not_levels": (
                    "SOL pos/ms in this file drifts after October. That is a sampling artefact, "
                    "so the primary features are changes and a 14-day z-score. Levels are scored "
                    "and not selected from the test or hold-out."
                ),
                "lag": "daily candle uses the previous session; 1h/4h use the last completed UTC day only",
                "glassnode_in_long_backtest": False,
                "coverage_family": COVERAGE_FAMILY,
                "bonferroni_coverage": 0.05 / 180,
                "glassnode_family": GLASSNODE_FAMILY,
            },
            "series": series_payload,
            "glassnode": {
                "BTC": glassnode_next_day("BTC", root),
                "SOL": glassnode_next_day("SOL", root),
            },
        }
    )
