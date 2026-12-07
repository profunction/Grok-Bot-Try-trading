"""Multi-coin trend + risk-parity portfolio, its backtest, and a pooled per-coin test.

Protocol, fixed before the run:

- Universe: the non-stablecoin top 20 by market cap around January 2019 that have
  Binance USDT spot data (BSV has none). Coins that later collapsed or were delisted
  (EOS, XMR, WAVES, XEM, MKR) stay in, which limits survivorship bias. BCH is
  BCHABC/USDT until 2019-11-28 and BCH/USDT after. The list is from memory of the
  CoinMarketCap snapshot of that month, so the ranks near 20 are approximate.
- A coin is eligible on day ``i`` once it has 365 days of its own data and a HAR
  forecast and trend score exist. When a coin's data stops (delisting) it is sold
  at its last close. That is a little optimistic: real delistings can gap.
- Signals at the end of day ``i`` for day ``i + 1``: trend score (share of 20 / 60 /
  120-day returns that are positive) and next-day vol from ``har``. ``har`` rather
  than ``har_full``, because ``har_full`` was only better on the single-coin test set.
- ``trend_rp``: weight_j = trend_j / vol_j / sum_k(1 / vol_k) over eligible coins.
  All trends up means fully invested, inverse-vol weighted; fewer means more cash.
- ``trend_rp_vt``: the same weights scaled so ex-ante portfolio vol is 40% a year
  (90-day correlations, HAR vols), gross exposure capped at 1. No leverage, no shorts.
- Benchmarks: BTC buy and hold, equal-weight basket of eligible coins, inverse-vol
  basket without the trend (``rp_hold``), and equal weight times trend (``trend_ew``).
- Rebalance a coin only when its weight moves by more than 0.02 (or to exit).
  10 bps of traded notional.
- Test block: 2019-08-18 .. end, the same as the single-coin study.
- Sharpe tests (stationary block bootstrap, mean block 20 days, 5000 draws):
  trend_rp_vt vs equal-weight hold, trend_rp_vt vs BTC hold, trend_rp vs rp_hold.
  Bonferroni 0.05 / 3.
- Pooled per-coin test: each coin alone, trend weight vs its own buy and hold, on
  the days it is eligible in the test block. The statistic is the mean Sharpe
  difference across coins, bootstrapped on shared dates so cross-coin correlation
  is kept.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from kronos_analysis.vol import models
from kronos_analysis.vol.realized import daily_realized
from kronos_analysis.vol.study import (
    BLOCK,
    DRAWS,
    _sharpe,
    load_hourly,
    performance,
    stationary_bootstrap_indices,
    trend_score,
)

UNIVERSE_2019 = (
    "BTC", "XRP", "ETH", "EOS", "BCH", "LTC", "TRX", "XLM", "BNB", "ADA",
    "XMR", "IOTA", "DASH", "XEM", "ETC", "MKR", "NEO", "ZEC", "WAVES", "DOGE",
)
TEST_START = pd.Timestamp("2019-08-18", tz="UTC")
RECENT_START = pd.Timestamp("2024-12-09", tz="UTC")
ELIGIBLE_AFTER = 365
TARGET_VOL = 0.40
CORR_DAYS = 90
CORR_MIN = 60
BAND = 0.02
COST_BPS = 10.0
VOL_MODEL = "har"


# ---------------------------------------------------------------- data


def load_coin_hourly(coin: str, refresh: bool = False) -> tuple[pd.DataFrame, str]:
    if coin != "BCH":
        return load_hourly(f"{coin}/USDT", refresh=refresh)
    # BCH traded as BCHABC/USDT on Binance until the ticker went back to BCH.
    old, _ = load_hourly("BCHABC/USDT", refresh=refresh, min_days=0)
    new, source = load_hourly("BCH/USDT", refresh=refresh)
    old = old[old["timestamps"] < new["timestamps"].iloc[0]]
    return pd.concat([old, new], ignore_index=True), f"{source}+BCHABC"


@dataclass
class Panel:
    days: pd.DatetimeIndex
    coins: list[str]
    close: np.ndarray  # days x coins
    ret: np.ndarray
    vol: np.ndarray  # HAR next-day SD, made at the end of the row's day
    trend: np.ndarray
    eligible: np.ndarray  # bool, at the end of the row's day
    sources: dict[str, str]


def coin_signals(daily: pd.DataFrame) -> pd.DataFrame:
    forecast = getattr(models, VOL_MODEL)(daily, 1)
    out = pd.DataFrame(index=daily.index)
    out["close"] = daily["close"]
    out["ret"] = daily["ret"]
    out["vol"] = np.sqrt(forecast)
    out["trend"] = trend_score(daily["close"].to_numpy(dtype=float))
    age = np.arange(len(daily))
    out["eligible"] = (
        (age >= ELIGIBLE_AFTER)
        & np.isfinite(out["vol"].to_numpy())
        & np.isfinite(out["trend"].to_numpy())
        & np.isfinite(out["close"].to_numpy())
    )
    return out


def build_panel(coins=UNIVERSE_2019, refresh: bool = False, hourly: dict | None = None) -> Panel:
    frames = {}
    sources = {}
    for coin in coins:
        if hourly is not None:
            frame, source = hourly[coin]
        else:
            frame, source = load_coin_hourly(coin, refresh=refresh)
        frames[coin] = coin_signals(daily_realized(frame))
        sources[coin] = source
    start = min(frame.index.min() for frame in frames.values())
    end = max(frame.index.max() for frame in frames.values())
    days = pd.date_range(start, end, freq="D", tz="UTC")
    columns = list(frames)

    def stack(name, fill=np.nan):
        return np.column_stack([frames[c][name].reindex(days).to_numpy(dtype=float) for c in columns])

    eligible = np.column_stack(
        [frames[c]["eligible"].astype(bool).reindex(days, fill_value=False).to_numpy(dtype=bool) for c in columns]
    )
    return Panel(days, columns, stack("close"), stack("ret"), stack("vol"), stack("trend"), eligible, sources)


# ---------------------------------------------------------------- weights


def correlation(returns: np.ndarray) -> np.ndarray:
    """Pairwise correlation with NaNs; missing pairs get the mean of the known ones."""
    frame = pd.DataFrame(returns)
    corr = frame.corr(min_periods=CORR_MIN).to_numpy()
    k = corr.shape[0]
    off = corr[~np.eye(k, dtype=bool)]
    fill = float(np.nanmean(off)) if np.isfinite(off).any() else 0.5
    corr = np.where(np.isfinite(corr), corr, fill)
    np.fill_diagonal(corr, 1.0)
    return corr


def weights_for_day(panel: Panel, i: int, scheme: str, target_vol: float = TARGET_VOL) -> np.ndarray:
    """Target weights decided at the end of day ``i`` (for day ``i + 1``)."""
    k = len(panel.coins)
    w = np.zeros(k)
    ok = panel.eligible[i]
    if not ok.any():
        return w
    vol = panel.vol[i]
    trend = panel.trend[i]
    if scheme == "ew_hold":
        w[ok] = 1.0 / ok.sum()
        return w
    if scheme == "trend_ew":
        w[ok] = trend[ok] / ok.sum()
        return w
    inv = np.zeros(k)
    inv[ok] = 1.0 / vol[ok]
    base = inv / inv.sum()
    if scheme == "rp_hold":
        return base
    w = base * np.where(ok, trend, 0.0)
    if scheme == "trend_rp":
        return w
    if scheme != "trend_rp_vt":
        raise ValueError(f"unknown scheme {scheme}")
    gross = w.sum()
    if gross <= 0:
        return w
    lo = max(0, i - CORR_DAYS + 1)
    idx = np.flatnonzero(ok)
    corr = correlation(panel.ret[lo : i + 1][:, idx])
    sd = vol[idx]
    cov = corr * np.outer(sd, sd)
    port_sd = math.sqrt(float(w[idx] @ cov @ w[idx])) * math.sqrt(365)
    scale = min(target_vol / port_sd if port_sd > 0 else 1.0, 1.0 / gross)
    return w * scale


# ---------------------------------------------------------------- simulation


def simulate(panel: Panel, desired: np.ndarray, rows: np.ndarray, band=BAND, cost_bps: float = COST_BPS) -> dict:
    """Multi-coin long-only book. ``desired[t]`` is the target for day ``rows[t]``.

    ``band`` is one number or one per row.
    """
    bands = np.broadcast_to(np.asarray(band, dtype=float), (len(rows),))
    k = len(panel.coins)
    w = np.zeros(k)
    n = len(rows)
    out_ret = np.zeros(n)
    gross_exp = np.zeros(n)
    turnover = np.zeros(n)
    for t, day in enumerate(rows):
        target = desired[t]
        delta = target - w
        trade = (np.abs(delta) > bands[t]) | ((target == 0) & (w > 0))
        traded = float(np.abs(delta[trade]).sum())
        w = np.where(trade, target, w)
        turnover[t] = traded
        gross_exp[t] = w.sum()
        r = panel.ret[day]
        missing = ~np.isfinite(r)
        g = np.where(missing, 0.0, np.expm1(np.nan_to_num(r)))
        port = float(w @ g)
        out_ret[t] = port - traded * cost_bps / 1e4
        # Drift. A coin with no return that day was sold at its last close.
        value = w * (1 + g)
        value[missing] = 0.0
        cash = 1.0 - w.sum() + w[missing].sum()
        total = value.sum() + cash
        w = value / total if total > 0 else np.zeros(k)
    return {"returns": out_ret, "gross": gross_exp, "turnover": turnover}


def _periods(days: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    out = {str(year): np.asarray(days.year == year) for year in sorted(set(days.year))}
    out["since_2024-12-09"] = np.asarray(days >= RECENT_START)
    return out


def sharpe_diff_bootstrap(a: np.ndarray, b: np.ndarray, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    observed = _sharpe(a) - _sharpe(b)
    draws = np.empty(DRAWS)
    for d in range(DRAWS):
        idx = stationary_bootstrap_indices(len(a), BLOCK, rng)
        draws[d] = _sharpe(a[idx]) - _sharpe(b[idx])
    return {
        "diff": float(observed),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "p_one_sided": float(np.mean(draws <= 0)),
    }


def _col_sharpe(matrix: np.ndarray) -> np.ndarray:
    mean = np.nanmean(matrix, axis=0)
    sd = np.nanstd(matrix, axis=0, ddof=1)
    return np.where(sd > 0, mean / sd * math.sqrt(365), np.nan)


def pooled_coin_test(panel: Panel, rows: np.ndarray, seed: int = 11) -> dict:
    """Each coin alone: trend weight vs buy and hold, on its eligible test days."""
    k = len(panel.coins)
    hold = np.full((len(rows), k), np.nan)
    trend = np.full((len(rows), k), np.nan)
    per_coin = {}
    for j, coin in enumerate(panel.coins):
        prev = rows - 1
        live = panel.eligible[prev, j] & np.isfinite(panel.ret[rows, j])
        if live.sum() < 180:
            continue
        r = np.expm1(panel.ret[rows, j])
        weight = panel.trend[prev, j]
        sub_rows = rows[live]
        single = Panel(
            panel.days, [coin], panel.close[:, [j]], panel.ret[:, [j]], panel.vol[:, [j]],
            panel.trend[:, [j]], panel.eligible[:, [j]], {},
        )
        sim = simulate(single, weight[live][:, None], sub_rows, band=0.10)
        hold[live, j] = r[live]
        trend[live, j] = sim["returns"]
        per_coin[coin] = {
            "days": int(live.sum()),
            "hold": performance(r[live]),
            "trend": performance(sim["returns"]),
            "sharpe_diff": float(_sharpe(sim["returns"]) - _sharpe(r[live])),
        }
    used = [j for j, coin in enumerate(panel.coins) if coin in per_coin]
    hold = hold[:, used]
    trend = trend[:, used]
    observed = float(np.mean(_col_sharpe(trend) - _col_sharpe(hold)))
    rng = np.random.default_rng(seed)
    draws = np.empty(DRAWS)
    for d in range(DRAWS):
        idx = stationary_bootstrap_indices(len(rows), BLOCK, rng)
        draws[d] = np.nanmean(_col_sharpe(trend[idx]) - _col_sharpe(hold[idx]))
    diffs = [body["sharpe_diff"] for body in per_coin.values()]
    return {
        "coins": len(per_coin),
        "mean_sharpe_diff": observed,
        "ci95": [float(np.nanquantile(draws, 0.025)), float(np.nanquantile(draws, 0.975))],
        "p_one_sided": float(np.nanmean(draws <= 0)),
        "coins_better": int(sum(diff > 0 for diff in diffs)),
        "per_coin": per_coin,
    }


SCHEMES = ("ew_hold", "rp_hold", "trend_ew", "trend_rp", "trend_rp_vt")


def run_portfolio(coins=UNIVERSE_2019, refresh: bool = False) -> tuple[dict, dict]:
    panel = build_panel(coins, refresh=refresh)
    rows = np.flatnonzero(panel.days >= TEST_START)
    rows = rows[rows > 0]
    days = panel.days[rows]
    sims = {}
    for scheme in SCHEMES:
        desired = np.vstack([weights_for_day(panel, day - 1, scheme) for day in rows])
        sims[scheme] = simulate(panel, desired, rows)
    btc = panel.coins.index("BTC")
    btc_ret = np.expm1(np.nan_to_num(panel.ret[rows, btc]))
    sims["btc_hold"] = {"returns": btc_ret, "gross": np.ones(len(rows)), "turnover": np.zeros(len(rows))}

    periods = _periods(days)
    report = {}
    for name, sim in sims.items():
        report[name] = {
            "performance": performance(sim["returns"]),
            "avg_gross": float(np.mean(sim["gross"])),
            "turnover_per_year": float(sim["turnover"].sum() / len(rows) * 365),
            "periods": {label: performance(sim["returns"][mask]) for label, mask in periods.items() if mask.sum() > 30},
        }
    tests = {
        "trend_rp_vt_vs_ew_hold": sharpe_diff_bootstrap(sims["trend_rp_vt"]["returns"], sims["ew_hold"]["returns"]),
        "trend_rp_vt_vs_btc_hold": sharpe_diff_bootstrap(sims["trend_rp_vt"]["returns"], sims["btc_hold"]["returns"]),
        "trend_rp_vs_rp_hold": sharpe_diff_bootstrap(sims["trend_rp"]["returns"], sims["rp_hold"]["returns"]),
    }
    eligible_counts = panel.eligible[rows - 1].sum(axis=1)
    payload = {
        "schema_version": 1,
        "protocol": {
            "universe": list(panel.coins),
            "eligible_after_days": ELIGIBLE_AFTER,
            "vol_model": VOL_MODEL,
            "trend_lookbacks": [20, 60, 120],
            "target_vol": TARGET_VOL,
            "corr_days": CORR_DAYS,
            "band": BAND,
            "cost_bps": COST_BPS,
            "test_start": str(TEST_START.date()),
            "bonferroni_alpha": 0.05 / len(tests),
        },
        "coverage": {
            coin: {
                "first_day": str(panel.days[np.flatnonzero(np.isfinite(panel.close[:, j]))[0]].date()),
                "last_day": str(panel.days[np.flatnonzero(np.isfinite(panel.close[:, j]))[-1]].date()),
                "source": panel.sources.get(coin),
            }
            for j, coin in enumerate(panel.coins)
        },
        "eligible_coins": {
            "min": int(eligible_counts.min()),
            "median": float(np.median(eligible_counts)),
            "max": int(eligible_counts.max()),
        },
        "test_days": [str(days[0].date()), str(days[-1].date())],
        "strategies": report,
        "tests": tests,
        "pooled_single_coin": pooled_coin_test(panel, rows),
        "disclaimer": "Not investment advice. The trend filter is a rule, not a forecast.",
    }
    series = {"days": days, **{name: sim["returns"] for name, sim in sims.items()}, "gross_trend_rp_vt": sims["trend_rp_vt"]["gross"]}
    return payload, series
