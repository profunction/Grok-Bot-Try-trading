import pandas as pd
import pytest

from kronos_analysis.timeframes import (
    clamp_lookback,
    detect_market,
    future_timestamps,
    normalize_timeframe,
    split_crypto_symbol,
    walk_forward_slices,
)


def test_normalize_timeframe_aliases():
    assert normalize_timeframe("4H") == "4h"
    assert normalize_timeframe("60m") == "1h"
    with pytest.raises(ValueError):
        normalize_timeframe("2d")


def test_market_detection():
    assert detect_market("BTC/USDT") == "crypto"
    assert detect_market("sol-usdt") == "crypto"
    assert detect_market("ETHUSDT") == "crypto"
    assert detect_market("AAPL") == "equity"
    assert detect_market("GC=F") == "equity"
    assert detect_market("^GSPC") == "equity"
    assert detect_market("600519.SS") == "equity"


def test_split_crypto_symbol():
    assert split_crypto_symbol("btc/usdt") == ("BTC", "USDT")
    assert split_crypto_symbol("SOL-USDT") == ("SOL", "USDT")
    assert split_crypto_symbol("ETHUSDC") == ("ETH", "USDC")


def test_lookback_is_clipped_to_max_context():
    used, note = clamp_lookback(800, 512)
    assert used == 512
    assert "512" in note
    used, note = clamp_lookback(400, 512)
    assert used == 400
    assert note is None
    with pytest.raises(ValueError):
        clamp_lookback(1, 512)


def test_crypto_future_timestamps_keep_the_grid():
    last = pd.Timestamp("2024-01-05 10:00", tz="UTC")
    stamps = future_timestamps(last, "1h", 3, "crypto")
    assert list(stamps) == [
        last + pd.Timedelta(hours=1),
        last + pd.Timedelta(hours=2),
        last + pd.Timedelta(hours=3),
    ]


def test_equity_daily_timestamps_skip_the_weekend():
    friday = pd.Timestamp("2024-01-05", tz="UTC")
    stamps = future_timestamps(friday, "1d", 3, "equity")
    assert [stamp.day for stamp in stamps] == [8, 9, 10]
    assert all(stamp.weekday() < 5 for stamp in stamps)


def test_equity_intraday_jumps_to_monday():
    friday_night = pd.Timestamp("2024-01-05 23:00", tz="UTC")
    stamps = future_timestamps(friday_night, "1h", 2, "equity")
    assert stamps.iloc[0] == pd.Timestamp("2024-01-08 00:00", tz="UTC")
    assert stamps.iloc[1] == pd.Timestamp("2024-01-08 01:00", tz="UTC")


def test_walk_forward_ends_on_the_latest_bars():
    slices = walk_forward_slices(n_bars=100, lookback=10, pred_len=5, n_windows=3, stride=5)
    assert slices == [(75, 85), (80, 90), (85, 95)]
    with pytest.raises(ValueError):
        walk_forward_slices(20, lookback=10, pred_len=5, n_windows=3, stride=5)
