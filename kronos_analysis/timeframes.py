"""Timeframe parsing, market detection, and future candle timestamps."""

from __future__ import annotations

import re

import pandas as pd

TIMEFRAMES: dict[str, pd.Timedelta] = {
    "1m": pd.Timedelta(minutes=1),
    "3m": pd.Timedelta(minutes=3),
    "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15),
    "30m": pd.Timedelta(minutes=30),
    "1h": pd.Timedelta(hours=1),
    "2h": pd.Timedelta(hours=2),
    "4h": pd.Timedelta(hours=4),
    "6h": pd.Timedelta(hours=6),
    "8h": pd.Timedelta(hours=8),
    "12h": pd.Timedelta(hours=12),
    "1d": pd.Timedelta(days=1),
    "1w": pd.Timedelta(days=7),
}

SUPPORTED_TIMEFRAMES = tuple(TIMEFRAMES)


def normalize_timeframe(timeframe: str) -> str:
    key = timeframe.strip().lower()
    aliases = {"60m": "1h", "240m": "4h", "1day": "1d", "1wk": "1w", "d": "1d", "h": "1h"}
    key = aliases.get(key, key)
    if key not in TIMEFRAMES:
        supported = ", ".join(SUPPORTED_TIMEFRAMES)
        raise ValueError(f"unsupported timeframe {timeframe!r}. Choose one of: {supported}")
    return key


def timeframe_to_timedelta(timeframe: str) -> pd.Timedelta:
    return TIMEFRAMES[normalize_timeframe(timeframe)]


def detect_market(symbol: str) -> str:
    """Classify a symbol as ``crypto`` or ``equity`` (stocks, gold, indexes)."""
    text = symbol.strip()
    if not text:
        raise ValueError("symbol is empty")
    upper = text.upper()
    if "/" in text:
        return "crypto"
    if upper.endswith("=F") or text.startswith("^") or "." in text:
        return "equity"
    if "-" in text:
        _base, quote = text.split("-", 1)
        if quote.upper() in {"USD", "USDT", "USDC", "BUSD", "BTC", "ETH"}:
            return "crypto"
    compact = re.sub(r"[\s_\-]", "", upper)
    if compact.endswith(("USDT", "USDC", "BUSD")):
        return "crypto"
    if re.fullmatch(r"[A-Z]{6,12}", compact) and compact.endswith("USD"):
        return "crypto"
    if re.fullmatch(r"[A-Za-z]{1,6}", text):
        return "equity"
    return "equity"


def resolve_market(symbol: str, market: str = "auto") -> str:
    choice = (market or "auto").strip().lower()
    if choice not in {"auto", "crypto", "equity"}:
        raise ValueError("market must be auto, crypto, or equity")
    if choice == "auto":
        return detect_market(symbol)
    return choice


def split_crypto_symbol(symbol: str) -> tuple[str, str]:
    text = symbol.strip().upper().replace("_", "/")
    if "/" in text:
        base, quote = text.split("/", 1)
    elif "-" in text:
        base, quote = text.split("-", 1)
    elif text.endswith("USDT"):
        base, quote = text[:-4], "USDT"
    elif text.endswith("USDC"):
        base, quote = text[:-4], "USDC"
    elif text.endswith("BUSD"):
        base, quote = text[:-4], "BUSD"
    elif text.endswith("USD"):
        base, quote = text[:-3], "USD"
    else:
        raise ValueError(
            f"cannot parse crypto pair {symbol!r}. Use BASE/QUOTE, for example BTC/USDT."
        )
    base = base.strip()
    quote = quote.strip()
    if not base or not quote or "/" in base or "/" in quote:
        raise ValueError(f"cannot parse crypto pair {symbol!r}")
    return base, quote


def clamp_lookback(lookback: int, max_context: int) -> tuple[int, str | None]:
    """Clip lookback to the model context. Returns the used length and a note."""
    if lookback < 2:
        raise ValueError("lookback must be at least 2")
    if max_context < 2:
        raise ValueError("max_context must be at least 2")
    if lookback > max_context:
        return (
            max_context,
            f"lookback {lookback} is above max_context {max_context}; "
            f"using the most recent {max_context} bars",
        )
    if lookback < 64:
        return (
            lookback,
            f"lookback {lookback} is short for Kronos (context up to {max_context}); "
            "forecasts from a short window are weak",
        )
    return lookback, None


def safe_symbol(symbol: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", symbol.strip())
    return cleaned.strip("._") or "symbol"


def future_timestamps(
    last: pd.Timestamp,
    timeframe: str,
    pred_len: int,
    market: str,
) -> pd.Series:
    """Build the next ``pred_len`` candle open times after ``last``.

    Crypto steps on a fixed grid, including weekends. Equity daily and weekly
    bars step on weekdays. Equity intraday bars skip Saturday and Sunday but
    do not model exchange sessions; hour features are UTC.
    """
    if pred_len < 1:
        raise ValueError("pred_len must be at least 1")
    timeframe = normalize_timeframe(timeframe)
    delta = TIMEFRAMES[timeframe]
    cursor = pd.Timestamp(last)
    if cursor.tzinfo is None:
        cursor = cursor.tz_localize("UTC")
    else:
        cursor = cursor.tz_convert("UTC")

    if market == "equity" and timeframe == "1d":
        start = (cursor + pd.Timedelta(days=1)).normalize()
        dates = pd.bdate_range(start=start, periods=pred_len, tz="UTC")
        return pd.Series(dates)

    if market == "equity" and timeframe == "1w":
        stamps = []
        current = cursor
        while len(stamps) < pred_len:
            current = current + pd.Timedelta(days=7)
            if current.weekday() >= 5:
                current = current + pd.Timedelta(days=(7 - current.weekday()))
            stamps.append(current)
        return pd.Series(stamps)

    stamps = []
    current = cursor
    guard = 0
    # Equity intraday bars skip the weekend in one jump so a 1-minute grid
    # does not have to walk every Saturday and Sunday slot.
    while len(stamps) < pred_len:
        current = current + delta
        guard += 1
        if guard > pred_len + 32:
            raise RuntimeError(f"could not build {pred_len} future timestamps for {timeframe}")
        if market == "equity" and current.weekday() >= 5:
            days_ahead = 7 - int(current.weekday())
            monday = (current + pd.Timedelta(days=days_ahead)).normalize()
            current = monday - delta
            continue
        stamps.append(current)
    return pd.Series(stamps)


def walk_forward_slices(
    n_bars: int,
    lookback: int,
    pred_len: int,
    n_windows: int,
    stride: int,
) -> list[tuple[int, int]]:
    """Context ``[start, end)`` indexes, oldest window first.

    The last window forecasts the most recent ``pred_len`` bars.
    """
    if n_windows < 1:
        raise ValueError("windows must be at least 1")
    if stride < 1:
        raise ValueError("stride must be at least 1")
    if lookback < 2 or pred_len < 1:
        raise ValueError("lookback must be >= 2 and pred_len must be >= 1")
    needed = lookback + (n_windows - 1) * stride + pred_len
    if n_bars < needed:
        raise ValueError(
            f"need at least {needed} bars for lookback={lookback}, "
            f"pred_len={pred_len}, windows={n_windows}, stride={stride}; got {n_bars}"
        )
    last_end = n_bars - pred_len
    slices = []
    for i in range(n_windows):
        end = last_end - (n_windows - 1 - i) * stride
        start = end - lookback
        slices.append((start, end))
    return slices
