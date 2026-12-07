"""Volatility forecast study and a volatility-targeted position rule.

Protocol, fixed before the run:

- Data: Binance spot 1h bars, about four years, turned into UTC daily RV.
- Days ``[0, 365)`` are burn-in. ``[365, 730)`` is validation. ``[730, end)`` is test.
  Every forecast is walk-forward, so the split only says which days are scored where.
- Forecasters are listed in :mod:`kronos_analysis.vol.models`. The one used for
  sizing is the lowest validation QLIKE at h = 1, excluding ``naive``.
- Losses: QLIKE (robust to the noise in RV as a proxy, Patton 2011) and MSE of log
  variance. Diebold-Mariano with Newey-West lags ``max(5, 2h)`` against ``roll30``.
- Sizing: long-only weight ``min(cap, target / forecast_vol)``, cap 1.0 (no leverage),
  set at the end of day ``i`` for day ``i + 1``. Target annual vol is the median
  daily RV (annualized) over burn-in plus validation, so it never sees the test.
  A rebalance happens only when the target weight differs from the drifted weight
  by more than 0.10. Costs are 10 bps of traded notional.
- Benchmarks: buy and hold, and a constant weight equal to the strategy's average
  test weight (same average exposure, fairer for drawdown).
- Sharpe difference: stationary block bootstrap, mean block 20 days, 5000 draws.
- Multiple tests: 3 assets x Sharpe difference, Bonferroni 0.05 / 3.

Round two, added after round one had been read:

- History extended to everything Binance serves (BTC and ETH from 2017-08, SOL
  from 2020-08). The burn-in / validation / test rule is unchanged, so the test
  block now starts in 2019 (2021 for SOL) and covers a bull market too.
- Two more HAR variants (``har_gk``, ``har_full``). Still chosen on validation.
- A long-only trend filter: the share of 20 / 60 / 120-day past returns that are
  positive. Lookbacks are textbook values, not tuned. It is tested alone and
  multiplied into the vol-target weight. Sharpe tests against buy and hold:
  3 assets x 3 strategies, Bonferroni 0.05 / 9.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from kronos_analysis.vol import models
from kronos_analysis.vol.realized import annualize, daily_realized

BURN_IN = 365
VALIDATION = 365
HORIZONS = (1, 7)
CAP = 1.0
BAND = 0.10
COST_BPS = 10.0
BLOCK = 20
DRAWS = 5000
Z80 = stats.norm.ppf(0.9)
Z95 = stats.norm.ppf(0.975)
DEFAULT_SYMBOLS = ("BTC/USDT", "ETH/USDT", "SOL/USDT")
HOURS = 90000  # more than Binance has for these pairs, so this is "all of it"
TREND_LOOKBACKS = (20, 60, 120)
CACHE = Path(".cache/vol")


# ---------------------------------------------------------------- losses and tests


def qlike(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    ratio = actual / forecast
    return ratio - np.log(ratio) - 1.0


def log_mse(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    return (np.log(actual) - np.log(forecast)) ** 2


def newey_west_var(series: np.ndarray, lags: int) -> float:
    x = series - series.mean()
    n = len(x)
    var = float(x @ x) / n
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1.0 - lag / (lags + 1.0)
        var += 2.0 * weight * float(x[lag:] @ x[:-lag]) / n
    return var


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int) -> dict:
    """Negative ``stat`` means ``a`` has the lower loss. Two-sided normal p-value."""
    diff = loss_a - loss_b
    var = newey_west_var(diff, lags)
    if var <= 0 or len(diff) < 10:
        return {"stat": None, "p": None, "mean_diff": float(diff.mean())}
    stat = float(diff.mean() / math.sqrt(var / len(diff)))
    return {"stat": stat, "p": float(2 * stats.norm.sf(abs(stat))), "mean_diff": float(diff.mean())}


# ---------------------------------------------------------------- sizing backtest


def target_weights(forecast_var: np.ndarray, target_ann: float, cap: float = CAP) -> np.ndarray:
    vol = annualize(forecast_var)
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = np.minimum(cap, target_ann / vol)
    return np.where(np.isfinite(weight), weight, np.nan)


def run_sizing(
    returns: np.ndarray,
    desired: np.ndarray,
    band: float = BAND,
    cost_bps: float = COST_BPS,
) -> dict:
    """Simulate a long-only book.

    ``desired[k]`` is the weight wanted for ``returns[k]``; it was computed before
    ``returns[k]`` was known. A missing desired weight keeps the current one. A missing
    return (data gap) earns nothing and the weight stays put.
    """
    n = len(returns)
    held = np.zeros(n)
    net = np.zeros(n)
    traded = np.zeros(n)
    weight = 0.0
    for k in range(n):
        want = desired[k]
        if not np.isnan(want) and abs(want - weight) > band:
            traded[k] = abs(want - weight)
            weight = float(want)
        held[k] = weight
        r = returns[k]
        if np.isnan(r):
            net[k] = -traded[k] * cost_bps / 1e4
            continue
        gross = math.exp(r) - 1.0
        net[k] = weight * gross - traded[k] * cost_bps / 1e4
        # The weight drifts with the asset over the day.
        value = weight * (1 + gross)
        weight = value / (value + (1 - weight)) if (value + 1 - weight) > 0 else 0.0
    return {"weights": held, "returns": net, "turnover": traded}


def performance(simple_returns: np.ndarray, days: int = 365) -> dict:
    r = np.nan_to_num(np.asarray(simple_returns, dtype=float))
    equity = np.cumprod(1 + r)
    peak = np.maximum.accumulate(equity)
    drawdown = equity / peak - 1
    years = len(r) / days
    sd = float(np.std(r, ddof=1))
    return {
        "total_return": float(equity[-1] - 1),
        "cagr": float(equity[-1] ** (1 / years) - 1) if years > 0 and equity[-1] > 0 else None,
        "ann_vol": sd * math.sqrt(days),
        "sharpe": float(np.mean(r) / sd * math.sqrt(days)) if sd > 0 else None,
        "max_drawdown": float(drawdown.min()),
        "worst_day": float(r.min()),
        "calmar": (
            float((equity[-1] ** (1 / years) - 1) / -drawdown.min())
            if years > 0 and drawdown.min() < 0 and equity[-1] > 0
            else None
        ),
    }


def _sharpe(r: np.ndarray) -> float:
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(365)) if sd > 0 else 0.0


def stationary_bootstrap_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    restart = rng.random(n) < 1.0 / block
    starts = rng.integers(n, size=n)
    for t in range(1, n):
        idx[t] = starts[t] if restart[t] else (idx[t - 1] + 1) % n
    return idx


def sharpe_difference(a: np.ndarray, b: np.ndarray, seed: int = 7) -> dict:
    a = np.nan_to_num(a)
    b = np.nan_to_num(b)
    rng = np.random.default_rng(seed)
    observed = _sharpe(a) - _sharpe(b)
    draws = np.empty(DRAWS)
    for k in range(DRAWS):
        idx = stationary_bootstrap_indices(len(a), BLOCK, rng)
        draws[k] = _sharpe(a[idx]) - _sharpe(b[idx])
    # One-sided: how often the resampled difference is at or below zero.
    return {
        "diff": observed,
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "p_one_sided": float(np.mean(draws <= 0)),
    }


def drawdown_curve(simple_returns: np.ndarray) -> np.ndarray:
    equity = np.cumprod(1 + np.nan_to_num(simple_returns))
    return equity / np.maximum.accumulate(equity) - 1


# ---------------------------------------------------------------- data


def fetch_full_history(symbol: str, hours: int = HOURS, min_days: int | None = None) -> tuple[pd.DataFrame, str]:
    """Every closed 1h Binance spot bar up to ``hours``, from the first host that answers."""
    from kronos_analysis.data import BINANCE_HOSTS, _binance_rows, parse_binance_klines
    from kronos_analysis.timeframes import split_crypto_symbol

    base, quote = split_crypto_symbol(symbol)
    errors = []
    for host in BINANCE_HOSTS:
        try:
            rows = _binance_rows(host, f"{base}{quote}", "1h", hours)
            frame = parse_binance_klines(rows, "1h")
            need = BURN_IN + VALIDATION + 180 if min_days is None else min_days
            if len(frame) < 24 * need:
                raise RuntimeError(f"only {len(frame)} bars")
            return frame, f"binance:{host.split('//', 1)[1]}"
        except Exception as exc:  # try the next mirror
            errors.append(f"{host}: {exc}")
    raise RuntimeError("; ".join(errors))


def load_hourly(
    symbol: str, refresh: bool = False, hours: int = HOURS, min_days: int | None = None
) -> tuple[pd.DataFrame, str]:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{symbol.replace('/', '_')}_1h_full.csv.gz"
    if path.exists() and not refresh:
        frame = pd.read_csv(path)
        frame["timestamps"] = pd.to_datetime(frame["timestamps"], utc=True)
        return frame, f"cache:{path}"
    frame, source = fetch_full_history(symbol, hours, min_days=min_days)
    frame.to_csv(path, index=False)
    return frame, source


def update_hourly(symbol: str, now=None) -> tuple[pd.DataFrame, str]:
    """Load the cache and append the bars closed since its last row.

    A delisted pair returns nothing new and keeps its old history.
    """
    from kronos_analysis.data import BINANCE_HOSTS, _binance_rows, parse_binance_klines
    from kronos_analysis.timeframes import split_crypto_symbol

    frame, source = load_hourly(symbol)
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    last = frame["timestamps"].iloc[-1]
    missing = int((now - last) / pd.Timedelta(hours=1)) + 3
    if missing <= 3:
        return frame, source
    base, quote = split_crypto_symbol(symbol)
    for host in BINANCE_HOSTS:
        try:
            rows = _binance_rows(host, f"{base}{quote}", "1h", min(missing, HOURS))
            fresh = parse_binance_klines(rows, "1h")
        except Exception:
            continue
        merged = (
            pd.concat([frame, fresh], ignore_index=True)
            .drop_duplicates("timestamps", keep="last")
            .sort_values("timestamps")
            .reset_index(drop=True)
        )
        merged.to_csv(CACHE / f"{symbol.replace('/', '_')}_1h_full.csv.gz", index=False)
        return merged, f"binance:{host.split('//', 1)[1]}"
    return frame, source


# ---------------------------------------------------------------- study


@dataclass
class Split:
    validation: slice
    test: slice


def make_split(n: int) -> Split:
    if n < BURN_IN + VALIDATION + 180:
        raise ValueError(f"need at least {BURN_IN + VALIDATION + 180} days, got {n}")
    return Split(slice(BURN_IN, BURN_IN + VALIDATION), slice(BURN_IN + VALIDATION, n))


def _score(actual: np.ndarray, forecasts: dict[str, np.ndarray], rows: slice, h: int) -> dict:
    """Score every model on the days in ``rows`` where all models and the target exist."""
    mask = np.zeros(len(actual), dtype=bool)
    mask[rows] = True
    mask &= ~np.isnan(actual) & (actual > 0)
    for values in forecasts.values():
        mask &= ~np.isnan(values) & (values > 0)
    lags = max(5, 2 * h)
    bench_q = qlike(actual[mask], forecasts["roll30"][mask])
    bench_m = log_mse(actual[mask], forecasts["roll30"][mask])
    naive_q = qlike(actual[mask], forecasts["naive"][mask]).mean()
    out = {"n": int(mask.sum()), "models": {}}
    for name, values in forecasts.items():
        q = qlike(actual[mask], values[mask])
        m = log_mse(actual[mask], values[mask])
        mz = stats.linregress(np.log(values[mask]), np.log(actual[mask]))
        out["models"][name] = {
            "qlike": float(q.mean()),
            "log_mse": float(m.mean()),
            "qlike_skill_vs_roll30": float(1 - q.mean() / bench_q.mean()),
            "qlike_skill_vs_naive": float(1 - q.mean() / naive_q),
            "mz_r2_log": float(mz.rvalue**2),
            "dm_qlike_vs_roll30": diebold_mariano(q, bench_q, lags) if name != "roll30" else None,
            "dm_logmse_vs_roll30": diebold_mariano(m, bench_m, lags) if name != "roll30" else None,
        }
    return out


def _coverage(returns_next: np.ndarray, forecast_var: np.ndarray, rows: slice) -> dict:
    mask = np.zeros(len(returns_next), dtype=bool)
    mask[rows] = True
    mask &= ~np.isnan(returns_next) & ~np.isnan(forecast_var)
    sd = np.sqrt(forecast_var[mask])
    r = np.abs(returns_next[mask])
    return {
        "n": int(mask.sum()),
        "inside_80": float(np.mean(r <= Z80 * sd)),
        "inside_95": float(np.mean(r <= Z95 * sd)),
        "beyond_3sd": float(np.mean(r > 3 * sd)),
    }


def study_symbol(symbol: str, refresh: bool = False) -> tuple[dict, dict]:
    hourly, source = load_hourly(symbol, refresh=refresh)
    daily = daily_realized(hourly)
    n = len(daily)
    split = make_split(n)
    rv = daily["rv"].to_numpy(dtype=float)
    returns = daily["ret"].to_numpy(dtype=float)
    returns_next = np.concatenate([returns[1:], [np.nan]])

    scores: dict = {}
    forecasts_by_h: dict = {}
    for h in HORIZONS:
        forecasts = models.all_forecasts(daily, h)
        forecasts_by_h[h] = forecasts
        actual = models.target_variance(rv, h)
        scores[f"h{h}"] = {
            "validation": _score(actual, forecasts, split.validation, h),
            "test": _score(actual, forecasts, split.test, h),
        }

    val = scores["h1"]["validation"]["models"]
    chosen = min((name for name in val if name != "naive"), key=lambda name: val[name]["qlike"])

    # Target vol from days that are all before the test block.
    pre_test = rv[: split.test.start]
    target_ann = float(np.nanmedian(annualize(pre_test)))

    f1 = forecasts_by_h[1]
    test_days = np.arange(split.test.start, n)
    # Weight for day k is set from the forecast made at the end of day k - 1.
    test_returns = returns[test_days]
    sizing = {}
    for name in models.MODEL_NAMES:
        desired = target_weights(f1[name][test_days - 1], target_ann)
        sim = run_sizing(test_returns, desired)
        sizing[name] = {
            "performance": performance(sim["returns"]),
            "avg_weight": float(np.mean(sim["weights"])),
            "turnover_per_year": float(sim["turnover"].sum() / len(test_days) * 365),
            "_sim": sim,
        }
    hold = run_sizing(test_returns, np.ones(len(test_days)), band=0.0)
    avg_w = sizing[chosen]["avg_weight"]
    const = run_sizing(test_returns, np.full(len(test_days), avg_w), band=0.0)

    # Round two: a fixed long-only trend filter, alone and on top of the vol target.
    trend = trend_score(daily["close"].to_numpy(dtype=float))
    vt_weights = target_weights(f1[chosen][test_days - 1], target_ann)
    trend_w = trend[test_days - 1]
    strategies = {
        "buy_hold": hold,
        "vol_target": sizing[chosen]["_sim"],
        "trend": run_sizing(test_returns, trend_w),
        "trend_vol_target": run_sizing(test_returns, trend_w * vt_weights),
    }
    test_index = daily.index[test_days]
    periods = _periods(test_index)
    strategy_report = {}
    for name, sim in strategies.items():
        strategy_report[name] = {
            "performance": performance(sim["returns"]),
            "avg_weight": float(np.mean(sim["weights"])),
            "time_in_market": float(np.mean(sim["weights"] > 0.05)),
            "turnover_per_year": float(sim["turnover"].sum() / len(test_days) * 365),
            "periods": {
                label: performance(sim["returns"][mask]) for label, mask in periods.items() if mask.sum() > 30
            },
        }
        if name != "buy_hold":
            strategy_report[name]["sharpe_vs_buy_hold"] = sharpe_difference(sim["returns"], hold["returns"])
    strategy_report["trend_vol_target"]["sharpe_vs_trend"] = sharpe_difference(
        strategies["trend_vol_target"]["returns"], strategies["trend"]["returns"]
    )

    chosen_returns = sizing[chosen]["_sim"]["returns"]
    test_rv = rv[test_days]
    strat_daily_vol = sizing[chosen]["_sim"]["weights"] * np.sqrt(np.nan_to_num(test_rv))

    result = {
        "symbol": symbol,
        "source": source,
        "days": n,
        "first_day": str(daily.index[0].date()),
        "last_day": str(daily.index[-1].date()),
        "validation_days": [str(daily.index[split.validation.start].date()), str(daily.index[split.validation.stop - 1].date())],
        "test_days": [str(daily.index[split.test.start].date()), str(daily.index[-1].date())],
        "forecast_scores": scores,
        "chosen_model": chosen,
        "target_ann_vol": target_ann,
        "coverage_test": {name: _coverage(returns_next, f1[name], split.test) for name in ("roll30", "ewma", chosen)},
        "sizing": {
            name: {key: value for key, value in body.items() if key != "_sim"} for name, body in sizing.items()
        },
        "buy_hold": performance(hold["returns"]),
        "constant_exposure": {"weight": avg_w, **performance(const["returns"])},
        "sharpe_vs_buy_hold": sharpe_difference(chosen_returns, hold["returns"]),
        "strategies": strategy_report,
        "realized_vol_stability": {
            # Spread of 30-day realized vol, annualized. Vol targeting should shrink it.
            "strategy_ann_vol_p10_p90": _rolling_vol_band(strat_daily_vol),
            "buy_hold_ann_vol_p10_p90": _rolling_vol_band(np.sqrt(np.nan_to_num(test_rv))),
        },
    }
    series = {
        "days": test_index,
        "realized_ann_vol": annualize(test_rv),
        "forecast_ann_vol": annualize(f1[chosen][test_days - 1]),
        "roll30_ann_vol": annualize(f1["roll30"][test_days - 1]),
        "strategy": chosen_returns,
        "buy_hold": hold["returns"],
        "constant": const["returns"],
        "weights": sizing[chosen]["_sim"]["weights"],
        "trend": strategies["trend"]["returns"],
        "trend_vol_target": strategies["trend_vol_target"]["returns"],
    }
    return result, series


def trend_score(close: np.ndarray, lookbacks=TREND_LOOKBACKS) -> np.ndarray:
    """Share of lookbacks whose past return is positive, known at the end of day ``i``.

    0, 1/3, 2/3 or 1 with the default three lookbacks. NaN until the longest one fits.
    A gap day reuses the last close.
    """
    filled = pd.Series(close).ffill().to_numpy()
    votes = []
    for lookback in lookbacks:
        past = np.full(len(filled), np.nan)
        past[lookback:] = filled[:-lookback]
        vote = (filled > past).astype(float)
        vote[np.isnan(past) | np.isnan(filled)] = np.nan
        votes.append(vote)
    return np.mean(np.vstack(votes), axis=0)


def _periods(index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    out = {str(year): np.asarray(index.year == year) for year in sorted(set(index.year))}
    out["since_2024-12-09"] = np.asarray(index >= pd.Timestamp("2024-12-09", tz="UTC"))
    return out


def _rolling_vol_band(daily_sd: np.ndarray) -> list[float]:
    rolling = pd.Series(daily_sd**2).rolling(30).mean().dropna().to_numpy()
    ann = annualize(rolling)
    return [float(np.quantile(ann, 0.1)), float(np.quantile(ann, 0.9))]


def run_study(symbols=DEFAULT_SYMBOLS, refresh: bool = False) -> tuple[dict, dict]:
    results = {}
    series = {}
    for symbol in symbols:
        results[symbol], series[symbol] = study_symbol(symbol, refresh=refresh)
    alpha = 0.05 / len(symbols)
    payload = {
        "schema_version": 1,
        "protocol": {
            "burn_in_days": BURN_IN,
            "validation_days": VALIDATION,
            "horizons": list(HORIZONS),
            "cap": CAP,
            "rebalance_band": BAND,
            "cost_bps": COST_BPS,
            "bootstrap": {"block_mean_days": BLOCK, "draws": DRAWS},
            "bonferroni_alpha_sharpe": alpha,
            "bonferroni_alpha_strategies": 0.05 / (3 * len(symbols)),
            "trend_lookbacks": list(TREND_LOOKBACKS),
            "selection": "lowest validation QLIKE at h=1, naive excluded",
        },
        "results": results,
        "disclaimer": "Not investment advice. Vol targeting changes risk, it does not predict direction.",
    }
    return payload, series
