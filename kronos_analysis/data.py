"""Fetch OHLCV candles from public endpoints that do not need an API key.

Crypto tries Binance (including the public market-data mirror), then OKX,
KuCoin, Kraken, and Coinbase. Stocks and gold use Yahoo Finance via yfinance.
Every frame is UTC, oldest first, and still-forming candles are dropped.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests

from kronos_analysis.timeframes import (
    normalize_timeframe,
    resolve_market,
    split_crypto_symbol,
    timeframe_to_timedelta,
)

BINANCE_HOSTS = (
    "https://api.binance.com",
    "https://data-api.binance.vision",
    "https://api1.binance.com",
    "https://api.binance.us",
)

OKX_BARS = {
    "1m": "1m",
    "3m": "3m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1h": "1H",
    "2h": "2H",
    "4h": "4H",
    "6h": "6H",
    "12h": "12H",
    "1d": "1D",
    "1w": "1W",
}

KUCOIN_TYPES = {
    "1m": "1min",
    "3m": "3min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1hour",
    "2h": "2hour",
    "4h": "4hour",
    "6h": "6hour",
    "8h": "8hour",
    "12h": "12hour",
    "1d": "1day",
    "1w": "1week",
}

KRAKEN_MINUTES = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
    "1w": 10080,
}

COINBASE_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "6h": 21600,
    "1d": 86400,
}

OHLCV_COLUMNS = ["timestamps", "open", "high", "low", "close", "volume", "amount"]

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "kronos-analysis/0.1", "Accept": "application/json"})


@dataclass(frozen=True)
class FetchResult:
    frame: pd.DataFrame
    source: str
    symbol: str
    timeframe: str
    market: str


def _get_json(url: str, params: dict | None = None, timeout: float = 20.0):
    last_error: Exception | None = None
    for _attempt in range(2):
        try:
            response = _SESSION.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            last_error = exc
            continue
        if response.status_code >= 400:
            detail = response.text[:180].replace("\n", " ")
            raise RuntimeError(f"HTTP {response.status_code} from {url}: {detail}")
        try:
            return response.json()
        except ValueError as exc:
            raise RuntimeError(f"non-JSON response from {url}") from exc
    raise RuntimeError(f"request failed for {url}: {last_error}")


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=OHLCV_COLUMNS)


def _as_utc(now) -> pd.Timestamp:
    if now is None:
        stamp = pd.Timestamp.now(tz="UTC")
    else:
        stamp = pd.Timestamp(now)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        else:
            stamp = stamp.tz_convert("UTC")
    return stamp


def clean_ohlcv(frame: pd.DataFrame, timeframe: str, now=None, drop_incomplete: bool = True) -> pd.DataFrame:
    """Sort, de-duplicate, repair inverted high/low, and drop an open candle."""
    timeframe = normalize_timeframe(timeframe)
    if frame is None or len(frame) == 0:
        return _empty_frame()
    out = frame.copy()
    missing = [column for column in OHLCV_COLUMNS if column not in out.columns]
    if missing:
        raise ValueError(f"OHLCV frame is missing columns: {missing}")
    out = out[OHLCV_COLUMNS]
    out["timestamps"] = pd.to_datetime(out["timestamps"], utc=True)
    for column in ("open", "high", "low", "close", "volume", "amount"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = out.dropna(subset=["timestamps", "open", "high", "low", "close"])
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0.0)
    out["amount"] = out["amount"].fillna(out["volume"] * out["close"]).clip(lower=0.0)
    out = out.sort_values("timestamps").drop_duplicates("timestamps", keep="last")
    high = np.maximum(out["high"].to_numpy(), out[["open", "close"]].max(axis=1).to_numpy())
    low = np.minimum(out["low"].to_numpy(), out[["open", "close"]].min(axis=1).to_numpy())
    out["high"] = high
    out["low"] = low
    if timeframe in {"1d", "1w"}:
        out["timestamps"] = out["timestamps"].dt.floor("D")
        out = out.drop_duplicates("timestamps", keep="last")
    if drop_incomplete:
        delta = timeframe_to_timedelta(timeframe)
        close_time = out["timestamps"] + delta
        out = out.loc[close_time <= _as_utc(now)]
    return out.reset_index(drop=True)


def parse_binance_klines(rows, timeframe: str, now=None) -> pd.DataFrame:
    """Parse Binance kline rows: open time, OHLCV, close time, quote volume, ..."""
    records = []
    for row in rows:
        records.append(
            {
                "timestamps": pd.to_datetime(int(row[0]), unit="ms", utc=True),
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": float(row[5]),
                "amount": float(row[7]),
            }
        )
    return clean_ohlcv(pd.DataFrame.from_records(records), timeframe, now=now)


def parse_okx_candles(rows, timeframe: str, now=None) -> pd.DataFrame:
    """Parse OKX candles. Unconfirmed rows (confirm == 0) are skipped."""
    records = []
    for row in rows:
        if len(row) > 8 and str(row[8]) == "0":
            continue
        quote_volume = float(row[7]) if len(row) > 7 else float(row[5]) * float(row[4])
        records.append(
            {
                "timestamps": pd.to_datetime(int(row[0]), unit="ms", utc=True),
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": float(row[5]),
                "amount": quote_volume,
            }
        )
    return clean_ohlcv(pd.DataFrame.from_records(records), timeframe, now=now)


def parse_kucoin_candles(rows, timeframe: str, now=None) -> pd.DataFrame:
    """Parse KuCoin candles.

    KuCoin's order is time, open, close, high, low, volume, turnover.
    That is not OHLCV.
    """
    records = []
    for row in rows:
        records.append(
            {
                "timestamps": pd.to_datetime(int(row[0]), unit="s", utc=True),
                "open": float(row[1]),
                "close": float(row[2]),
                "high": float(row[3]),
                "low": float(row[4]),
                "volume": float(row[5]),
                "amount": float(row[6]) if len(row) > 6 else float(row[5]) * float(row[2]),
            }
        )
    return clean_ohlcv(pd.DataFrame.from_records(records), timeframe, now=now)


def parse_kraken_ohlc(rows, timeframe: str, now=None) -> pd.DataFrame:
    """Parse Kraken OHLC: time, open, high, low, close, vwap, volume, count."""
    records = []
    for row in rows:
        volume = float(row[6])
        vwap = float(row[5])
        records.append(
            {
                "timestamps": pd.to_datetime(int(row[0]), unit="s", utc=True),
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": volume,
                "amount": volume * vwap,
            }
        )
    return clean_ohlcv(pd.DataFrame.from_records(records), timeframe, now=now)


def parse_coinbase_candles(rows, timeframe: str, now=None) -> pd.DataFrame:
    """Parse Coinbase candles: time, low, high, open, close, volume."""
    records = []
    for row in rows:
        close = float(row[4])
        volume = float(row[5])
        records.append(
            {
                "timestamps": pd.to_datetime(int(row[0]), unit="s", utc=True),
                "open": float(row[3]),
                "high": float(row[2]),
                "low": float(row[1]),
                "close": close,
                "volume": volume,
                "amount": volume * close,
            }
        )
    return clean_ohlcv(pd.DataFrame.from_records(records), timeframe, now=now)


def _require_closed(frame: pd.DataFrame, limit: int, source: str) -> pd.DataFrame:
    if len(frame) < limit:
        raise RuntimeError(f"{source} returned {len(frame)} closed bars, need {limit}")
    return frame.tail(limit).reset_index(drop=True)


def _binance_rows(host: str, symbol: str, interval: str, needed: int) -> list:
    rows: list = []
    end_time = None
    while len(rows) < needed:
        batch = min(1000, needed - len(rows) if end_time is None else 1000)
        batch = min(1000, max(batch, 1))
        params = {"symbol": symbol, "interval": interval, "limit": min(1000, needed)}
        if end_time is not None:
            params["endTime"] = end_time
            params["limit"] = min(1000, needed)
        payload = _get_json(f"{host}/api/v3/klines", params)
        if isinstance(payload, dict):
            message = payload.get("msg") or str(payload)[:180]
            raise RuntimeError(message)
        if not payload:
            break
        rows = list(payload) + rows
        oldest = int(payload[0][0]) - 1
        if end_time == oldest:
            break
        end_time = oldest
        if len(payload) < params["limit"]:
            break
        if len(rows) >= needed:
            break
    unique = {}
    for row in rows:
        unique[int(row[0])] = row
    ordered = [unique[key] for key in sorted(unique)]
    return ordered[-needed:]


def fetch_binance(base: str, quote: str, timeframe: str, limit: int, now=None) -> tuple[pd.DataFrame, str]:
    symbol = f"{base}{quote}"
    errors = []
    for host in BINANCE_HOSTS:
        try:
            rows = _binance_rows(host, symbol, timeframe, limit + 3)
            frame = parse_binance_klines(rows, timeframe, now=now)
            return _require_closed(frame, limit, host), f"binance:{host.split('//', 1)[1]}"
        except Exception as exc:
            errors.append(f"{host}: {exc}")
    raise RuntimeError("; ".join(errors))


def _okx_pages(inst_id: str, bar: str, needed: int) -> list:
    rows: list = []
    after = None
    for page in range(12):
        if page == 0:
            url = "https://www.okx.com/api/v5/market/candles"
            params = {"instId": inst_id, "bar": bar, "limit": "300"}
        else:
            url = "https://www.okx.com/api/v5/market/history-candles"
            params = {"instId": inst_id, "bar": bar, "limit": "100", "after": after}
        payload = _get_json(url, params)
        if str(payload.get("code")) != "0":
            raise RuntimeError(payload.get("msg") or str(payload)[:180])
        batch = payload.get("data") or []
        if not batch:
            break
        rows.extend(batch)
        oldest = str(batch[-1][0])
        if after == oldest:
            break
        after = oldest
        if len(rows) >= needed:
            break
    return rows


def fetch_okx(base: str, quote: str, timeframe: str, limit: int, now=None) -> tuple[pd.DataFrame, str]:
    bar = OKX_BARS.get(timeframe)
    if bar is None:
        raise RuntimeError(f"OKX has no {timeframe} candle")
    rows = _okx_pages(f"{base}-{quote}", bar, limit + 5)
    frame = parse_okx_candles(rows, timeframe, now=now)
    return _require_closed(frame, limit, "okx"), "okx"


def fetch_kucoin(base: str, quote: str, timeframe: str, limit: int, now=None) -> tuple[pd.DataFrame, str]:
    ktype = KUCOIN_TYPES.get(timeframe)
    if ktype is None:
        raise RuntimeError(f"KuCoin has no {timeframe} candle")
    payload = _get_json(
        "https://api.kucoin.com/api/v1/market/candles",
        {"type": ktype, "symbol": f"{base}-{quote}"},
    )
    if str(payload.get("code")) != "200000":
        raise RuntimeError(payload.get("msg") or str(payload)[:180])
    frame = parse_kucoin_candles(payload.get("data") or [], timeframe, now=now)
    return _require_closed(frame, limit, "kucoin"), "kucoin"


def fetch_kraken(base: str, quote: str, timeframe: str, limit: int, now=None) -> tuple[pd.DataFrame, str]:
    minutes = KRAKEN_MINUTES.get(timeframe)
    if minutes is None:
        raise RuntimeError(f"Kraken has no {timeframe} candle")
    pair_base = "XBT" if base == "BTC" else base
    payload = _get_json(
        "https://api.kraken.com/0/public/OHLC",
        {"pair": f"{pair_base}{quote}", "interval": minutes},
    )
    if payload.get("error"):
        raise RuntimeError(str(payload["error"]))
    series = None
    for key, value in payload.get("result", {}).items():
        if key != "last" and isinstance(value, list):
            series = value
            break
    if not series:
        raise RuntimeError("Kraken returned no OHLC rows")
    frame = parse_kraken_ohlc(series, timeframe, now=now)
    return _require_closed(frame, limit, "kraken"), "kraken"


def fetch_coinbase(base: str, quote: str, timeframe: str, limit: int, now=None) -> tuple[pd.DataFrame, str]:
    granularity = COINBASE_SECONDS.get(timeframe)
    if granularity is None:
        raise RuntimeError(f"Coinbase has no {timeframe} candle")
    product_quote = "USD" if quote in {"USD", "USDT", "USDC"} else quote
    product = f"{base}-{product_quote}"
    end = _as_utc(now)
    rows: list = []
    for _page in range(8):
        start = end - pd.Timedelta(seconds=granularity * 290)
        payload = _get_json(
            f"https://api.exchange.coinbase.com/products/{product}/candles",
            {
                "granularity": granularity,
                "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        )
        if isinstance(payload, dict):
            raise RuntimeError(payload.get("message") or str(payload)[:180])
        if not payload:
            break
        rows.extend(payload)
        end = start
        if len(rows) >= limit + 5:
            break
    frame = parse_coinbase_candles(rows, timeframe, now=now)
    label = "coinbase" if product_quote == quote else f"coinbase:{product}"
    return _require_closed(frame, limit, "coinbase"), label


def _flatten_yf_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if isinstance(out.columns, pd.MultiIndex):
        chosen = None
        for level in range(out.columns.nlevels):
            values = [str(value).lower() for value in out.columns.get_level_values(level)]
            if "close" in values or "adj close" in values:
                chosen = level
                break
        if chosen is not None:
            out.columns = out.columns.get_level_values(chosen)
    out.columns = [str(column).strip().lower() for column in out.columns]
    return out


def _yf_download_plan(market: str, timeframe: str, limit: int) -> tuple[str, str | None, str]:
    """Return yfinance interval, optional pandas resample rule, and period."""
    resample = None
    if timeframe in {"2h", "4h", "6h", "8h", "12h"}:
        interval = "1h"
        resample = timeframe
        bars = limit * int(timeframe[:-1]) + 8
        download_tf = "1h"
    elif timeframe == "3m":
        raise RuntimeError("yfinance has no 3m bars; use 1m or 5m for equities")
    elif timeframe == "1w":
        interval = "1wk"
        bars = limit + 4
        download_tf = "1w"
    else:
        interval = timeframe
        bars = limit + 5
        download_tf = timeframe

    delta = timeframe_to_timedelta(download_tf)
    if market == "crypto":
        seconds = delta.total_seconds() * bars * 1.2
    else:
        factor = 1.7 if delta >= pd.Timedelta(days=1) else 4.0
        seconds = delta.total_seconds() * bars * factor
    days = max(2, int(seconds / 86400) + 2)
    if download_tf == "1m":
        days = min(days, 7)
    elif download_tf in {"5m", "15m", "30m"}:
        days = min(days, 59)
    elif download_tf == "1h":
        days = min(days, 729)
    if download_tf in {"1d", "1w"} and days > 3000:
        period = "max"
    else:
        period = f"{days}d"
    return interval, resample, period


def resample_ohlcv(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    indexed = frame.set_index("timestamps").sort_index()
    aggregated = (
        indexed.resample(rule, label="left", closed="left")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
                "amount": "sum",
            }
        )
        .dropna(subset=["open", "close"])
        .reset_index()
    )
    return aggregated


def _crypto_yf_symbol(base: str, quote: str) -> str:
    if quote in {"USD", "USDT", "USDC"}:
        return f"{base}-USD"
    return f"{base}-{quote}"


def fetch_yfinance(symbol: str, timeframe: str, limit: int, market: str, now=None) -> tuple[pd.DataFrame, str]:
    import yfinance as yf

    timeframe = normalize_timeframe(timeframe)
    if market == "crypto":
        base, quote = split_crypto_symbol(symbol)
        yf_symbol = _crypto_yf_symbol(base, quote)
        source = f"yfinance:{yf_symbol}"
    else:
        yf_symbol = symbol.strip()
        source = "yfinance"
    interval, rule, period = _yf_download_plan(market, timeframe, limit)
    kwargs = {
        "interval": interval,
        "period": period,
        "auto_adjust": False,
        "progress": False,
        "threads": False,
    }
    try:
        raw = yf.download(yf_symbol, multi_level_index=False, **kwargs)
    except TypeError:
        raw = yf.download(yf_symbol, **kwargs)
    if raw is None or len(raw) == 0:
        raise RuntimeError(f"yfinance returned no rows for {yf_symbol}")
    flat = _flatten_yf_columns(raw)
    rename = {}
    if "adj close" in flat.columns and "close" not in flat.columns:
        rename["adj close"] = "close"
    flat = flat.rename(columns=rename)
    if "close" not in flat.columns:
        raise RuntimeError(f"yfinance frame for {yf_symbol} has columns {list(flat.columns)}")
    volume = flat["volume"] if "volume" in flat.columns else 0.0
    close = flat["close"]
    frame = pd.DataFrame(
        {
            "timestamps": pd.to_datetime(flat.index, utc=True),
            "open": flat["open"] if "open" in flat.columns else close,
            "high": flat["high"] if "high" in flat.columns else close,
            "low": flat["low"] if "low" in flat.columns else close,
            "close": close,
            "volume": volume,
            "amount": pd.to_numeric(volume, errors="coerce").fillna(0.0)
            * pd.to_numeric(close, errors="coerce"),
        }
    )
    frame = clean_ohlcv(frame, "1h" if rule else timeframe, now=now, drop_incomplete=rule is None)
    if rule:
        frame = resample_ohlcv(frame, rule)
        frame = clean_ohlcv(frame, timeframe, now=now)
    return _require_closed(frame, limit, source), source


def fetch_ohlcv(
    symbol: str,
    timeframe: str,
    limit: int,
    market: str = "auto",
    source: str = "auto",
    now=None,
) -> FetchResult:
    """Fetch ``limit`` closed candles for ``symbol``.

    ``source`` is ``auto`` or one of binance, okx, kucoin, kraken, coinbase, yfinance.
    """
    if limit < 2:
        raise ValueError("limit must be at least 2")
    timeframe = normalize_timeframe(timeframe)
    resolved = resolve_market(symbol, market)
    source = (source or "auto").strip().lower()
    allowed = {"auto", "binance", "okx", "kucoin", "kraken", "coinbase", "yfinance"}
    if source not in allowed:
        raise ValueError(f"source must be one of: {', '.join(sorted(allowed))}")

    if resolved == "equity":
        if source not in {"auto", "yfinance"}:
            raise ValueError(f"equity symbols use yfinance; got source {source!r} for {symbol}")
        frame, label = fetch_yfinance(symbol, timeframe, limit, "equity", now=now)
        return FetchResult(frame, label, symbol, timeframe, "equity")

    base, quote = split_crypto_symbol(symbol)
    providers = {
        "binance": fetch_binance,
        "okx": fetch_okx,
        "kucoin": fetch_kucoin,
        "kraken": fetch_kraken,
        "coinbase": fetch_coinbase,
    }
    order = [source] if source in providers else ["binance", "okx", "kucoin", "kraken", "coinbase"]
    errors = []
    for name in order:
        try:
            frame, label = providers[name](base, quote, timeframe, limit, now)
            return FetchResult(frame, label, symbol, timeframe, "crypto")
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            if source == name:
                break
    if source in {"auto", "yfinance"}:
        try:
            frame, label = fetch_yfinance(symbol, timeframe, limit, "crypto", now=now)
            return FetchResult(frame, label, symbol, timeframe, "crypto")
        except Exception as exc:
            errors.append(f"yfinance: {exc}")
    detail = "\n".join(errors)
    raise RuntimeError(f"could not fetch OHLCV for {symbol} {timeframe}\n{detail}")


def _funding_table(raw: pd.DataFrame) -> pd.DataFrame:
    if "timestamps" in raw.columns and "funding_rate" in raw.columns:
        out = raw.loc[:, ["timestamps", "funding_rate"]].dropna()
        return out.sort_values("timestamps").drop_duplicates("timestamps").reset_index(drop=True)
    if "calc_time" in raw.columns and "last_funding_rate" in raw.columns:
        stamps = pd.to_datetime(raw["calc_time"].astype("int64"), unit="ms", utc=True)
        rate = pd.to_numeric(raw["last_funding_rate"], errors="coerce")
    elif "fundingTime" in raw.columns and "fundingRate" in raw.columns:
        stamps = pd.to_datetime(raw["fundingTime"].astype("int64"), unit="ms", utc=True)
        rate = pd.to_numeric(raw["fundingRate"], errors="coerce")
    else:
        raise ValueError(f"unrecognized funding columns: {list(raw.columns)}")
    out = pd.DataFrame({"timestamps": stamps, "funding_rate": rate}).dropna()
    return out.sort_values("timestamps").drop_duplicates("timestamps").reset_index(drop=True)


def _binance_vision_funding(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    months = pd.period_range(start.tz_convert("UTC").strftime("%Y-%m"), end.tz_convert("UTC").strftime("%Y-%m"), freq="M")
    frames = []
    for period in months:
        stamp = f"{period.year}-{int(period.month):02d}"
        url = (
            "https://data.binance.vision/data/futures/um/monthly/fundingRate/"
            f"{symbol}/{symbol}-fundingRate-{stamp}.zip"
        )
        try:
            response = _SESSION.get(url, timeout=30)
        except requests.RequestException:
            continue
        if response.status_code != 200 or not response.content:
            continue
        try:
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                name = archive.namelist()[0]
                table = pd.read_csv(io.BytesIO(archive.read(name)))
        except (zipfile.BadZipFile, ValueError, KeyError):
            continue
        frames.append(_funding_table(table))
    if not frames:
        return pd.DataFrame(columns=["timestamps", "funding_rate"])
    return _funding_table(pd.concat(frames, ignore_index=True))


def _okx_funding(base: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    inst = f"{base}-USDT-SWAP"
    rows = []
    after = None
    start_ms = int(start.timestamp() * 1000)
    for _page in range(40):
        params = {"instId": inst, "limit": "100"}
        if after is not None:
            params["after"] = str(after)
        payload = _get_json("https://www.okx.com/api/v5/public/funding-rate-history", params)
        if str(payload.get("code")) != "0":
            break
        batch = payload.get("data") or []
        if not batch:
            break
        rows.extend(batch)
        oldest = min(int(item["fundingTime"]) for item in batch)
        after = oldest
        if oldest <= start_ms:
            break
    if not rows:
        return pd.DataFrame(columns=["timestamps", "funding_rate"])
    table = pd.DataFrame(
        {
            "timestamps": pd.to_datetime([int(item["fundingTime"]) for item in rows], unit="ms", utc=True),
            "funding_rate": [float(item["fundingRate"]) for item in rows],
        }
    )
    table = table[(table["timestamps"] >= start - pd.Timedelta(days=3)) & (table["timestamps"] <= end + pd.Timedelta(days=1))]
    return _funding_table(table)


def fetch_perpetual_funding(base: str, start, end) -> tuple[pd.DataFrame, str]:
    """Binance USDT-M funding from the public archive, with OKX filling gaps.

    The live Binance futures API is geo-blocked in some regions. The monthly
    files on data.binance.vision are the same Binance perpetual rates.
    """
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    else:
        start = start.tz_convert("UTC")
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    else:
        end = end.tz_convert("UTC")
    symbol = f"{base.upper()}USDT"
    binance = _binance_vision_funding(symbol, start - pd.Timedelta(days=10), end)
    try:
        okx = _okx_funding(base.upper(), start - pd.Timedelta(days=10), end)
    except Exception:
        okx = pd.DataFrame(columns=["timestamps", "funding_rate"])
    if len(binance) == 0 and len(okx) == 0:
        return binance, "unavailable"
    if len(binance) == 0:
        return okx, "okx-usdt-swap"
    if len(okx) == 0:
        return binance, "binance-vision-um"
    combined = pd.concat([binance, okx], ignore_index=True)
    combined = combined.sort_values("timestamps").drop_duplicates("timestamps", keep="first")
    return combined.reset_index(drop=True), "binance-vision-um+okx-gapfill"


def attach_funding(frame: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill the latest funding print onto each candle open. Past-only."""
    out = frame.sort_values("timestamps").reset_index(drop=True)
    if funding is None or len(funding) == 0:
        out["funding_rate"] = np.nan
        return out
    rates = funding.sort_values("timestamps")
    merged = pd.merge_asof(out, rates, on="timestamps", direction="backward")
    return merged
