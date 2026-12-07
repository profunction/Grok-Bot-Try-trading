"""Paper trading for the trend portfolio. No exchange account, no real orders.

Each run:

1. Appends new 1h bars to the local cache for every coin in the universe.
2. Builds signals from completed UTC days only (bars from today are dropped).
3. Marks the paper book to the latest 1h close.
4. Once per UTC day, trades toward the target weights of the chosen configuration,
   with the same band and 10 bps cost as the backtest.
5. Writes ``state.json``, and appends to ``trades.csv`` and ``equity.csv``.

Run it once a day (for example from cron just after 00:00 UTC). Running it again the
same day only marks the book to market.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from kronos_analysis.vol.optimize import Config, config_weights, trend_matrix
from kronos_analysis.vol.portfolio import COST_BPS, UNIVERSE_2019, build_panel
from kronos_analysis.vol.study import load_hourly, update_hourly

STALE_DAYS = 3
DEFAULT_CONFIG = Config((10, 30, 90), "all", "ew", 0.05)


def config_from_study(path: Path) -> Config:
    """The configuration the walk-forward rule would pick today, or the fallback."""
    if not path.exists():
        return DEFAULT_CONFIG
    live = json.loads(path.read_text(encoding="utf-8"))["live_config"]
    return Config(tuple(live["lookbacks"]), live["signal"], live["weighting"], float(live["band"]))


def _load_live(coin: str, now: pd.Timestamp, update: bool) -> tuple[pd.DataFrame, str]:
    if coin == "BCH":
        old, _ = load_hourly("BCHABC/USDT", min_days=0)
        new, source = update_hourly("BCH/USDT", now) if update else load_hourly("BCH/USDT")
        old = old[old["timestamps"] < new["timestamps"].iloc[0]]
        return pd.concat([old, new], ignore_index=True), source
    symbol = f"{coin}/USDT"
    return update_hourly(symbol, now) if update else load_hourly(symbol)


def targets(config: Config, now=None, update: bool = True, coins=UNIVERSE_2019) -> dict:
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    today = now.floor("D")
    hourly = {}
    latest = {}
    for coin in coins:
        frame, source = _load_live(coin, now, update)
        latest[coin] = (frame["timestamps"].iloc[-1], float(frame["close"].iloc[-1]))
        hourly[coin] = (frame[frame["timestamps"] < today].reset_index(drop=True), source)
    panel = build_panel(coins, hourly=hourly)
    i = len(panel.days) - 1
    trends = {config.lookbacks: trend_matrix(panel, config.lookbacks)}
    weights = config_weights(panel, config, trends)[i]
    stale = {coin for coin, (stamp, _) in latest.items() if now - stamp > pd.Timedelta(days=STALE_DAYS)}
    out = {}
    for j, coin in enumerate(panel.coins):
        if coin in stale:
            continue
        out[coin] = {
            "weight": float(weights[j]),
            "trend": float(trends[config.lookbacks][i, j]) if np.isfinite(trends[config.lookbacks][i, j]) else None,
            "vol_ann": float(panel.vol[i, j] * np.sqrt(365)) if np.isfinite(panel.vol[i, j]) else None,
            "eligible": bool(panel.eligible[i, j]),
            "price": latest[coin][1],
            "price_time": str(latest[coin][0]),
        }
    return {"as_of_day": str(panel.days[i].date()), "config": config.label, "coins": out, "delisted_or_stale": sorted(stale)}


def _append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def run_paper(
    state_dir: Path,
    capital: float = 10_000.0,
    config: Config = DEFAULT_CONFIG,
    now=None,
    update: bool = True,
    force: bool = False,
    dry_run: bool = False,
    target_payload: dict | None = None,
) -> dict:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds") if now is None else str(pd.Timestamp(now))
    plan = target_payload if target_payload is not None else targets(config, now=now, update=update)
    state_path = state_dir / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {"created": stamp, "capital": capital, "cash": capital, "units": {}, "last_rebalance_day": None}
    prices = {coin: body["price"] for coin, body in plan["coins"].items()}

    # Coins that went stale (delisted) are closed at their last known price.
    for coin in list(state["units"]):
        if coin not in prices:
            last = state.get("last_prices", {}).get(coin, 0.0)
            state["cash"] += state["units"].pop(coin) * last

    holdings = {coin: units * prices[coin] for coin, units in state["units"].items()}
    equity = state["cash"] + sum(holdings.values())
    trades = []
    rebalance = force or state["last_rebalance_day"] != plan["as_of_day"]
    if rebalance:
        for coin, body in plan["coins"].items():
            current = holdings.get(coin, 0.0) / equity if equity > 0 else 0.0
            target = body["weight"]
            if abs(target - current) <= config.band and not (target == 0 and current > 0):
                continue
            notional = (target - current) * equity
            units = notional / body["price"]
            fee = abs(notional) * COST_BPS / 1e4
            state["units"][coin] = state["units"].get(coin, 0.0) + units
            if abs(state["units"][coin]) < 1e-12 or target == 0:
                state["units"].pop(coin, None)
            state["cash"] -= notional + fee
            trades.append(
                {
                    "time": stamp,
                    "as_of_day": plan["as_of_day"],
                    "coin": coin,
                    "side": "buy" if notional > 0 else "sell",
                    "units": abs(units),
                    "price": body["price"],
                    "notional": abs(notional),
                    "fee": fee,
                    "weight_before": current,
                    "weight_after": target,
                }
            )
        state["last_rebalance_day"] = plan["as_of_day"]
    holdings = {coin: units * prices[coin] for coin, units in state["units"].items()}
    equity = state["cash"] + sum(holdings.values())
    state["last_prices"] = prices
    state["config"] = plan["config"]
    summary = {
        "time": stamp,
        "as_of_day": plan["as_of_day"],
        "config": plan["config"],
        "equity": equity,
        "cash": state["cash"],
        "return_since_start": equity / state["capital"] - 1,
        "invested": 1 - state["cash"] / equity if equity > 0 else 0.0,
        "positions": {coin: {"units": state["units"][coin], "value": value, "weight": value / equity}
                      for coin, value in sorted(holdings.items(), key=lambda kv: -kv[1])},
        "targets": {coin: body["weight"] for coin, body in plan["coins"].items() if body["weight"] > 0},
        "trades": trades,
        "rebalanced": rebalance,
        "delisted_or_stale": plan["delisted_or_stale"],
    }
    if not dry_run:
        state_dir.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        _append_csv(state_dir / "trades.csv", trades)
        _append_csv(
            state_dir / "equity.csv",
            [{"time": stamp, "as_of_day": plan["as_of_day"], "equity": equity, "cash": state["cash"]}],
        )
    return summary
