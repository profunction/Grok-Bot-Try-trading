import pandas as pd

from kronos_analysis.data import (
    parse_binance_klines,
    parse_coinbase_candles,
    parse_kucoin_candles,
    parse_okx_candles,
)


FUTURE = pd.Timestamp("2030-01-01", tz="UTC")
PAST = pd.Timestamp("2020-01-01", tz="UTC")


def test_binance_parser_keeps_quote_volume_and_drops_the_open_candle():
    hour = 1_700_000_000_000
    rows = [
        [hour, "100", "110", "90", "105", "12.5", hour + 3_599_999, "1300.5", 10],
        [hour + 3_600_000, "105", "112", "104", "108", "1", hour + 7_199_999, "108", 2],
    ]
    closed = parse_binance_klines(rows, "1h", now=pd.to_datetime(hour + 3_600_000, unit="ms", utc=True))
    assert len(closed) == 1
    assert closed.loc[0, "close"] == 105
    assert closed.loc[0, "amount"] == 1300.5
    assert closed.loc[0, "timestamps"] == pd.to_datetime(hour, unit="ms", utc=True)

    both = parse_binance_klines(rows, "1h", now=FUTURE)
    assert len(both) == 2


def test_okx_skips_unconfirmed_candles():
    rows = [
        ["1700000000000", "10", "12", "9", "11", "5", "50", "55", "1"],
        ["1700003600000", "11", "13", "10", "12", "4", "40", "48", "0"],
    ]
    frame = parse_okx_candles(rows, "1h", now=FUTURE)
    assert len(frame) == 1
    assert frame.loc[0, "close"] == 11
    assert frame.loc[0, "amount"] == 55


def test_kucoin_column_order_is_open_close_high_low():
    # time, open, close, high, low, volume, turnover
    rows = [["1700000000", "10", "11", "15", "9", "100", "1000"]]
    frame = parse_kucoin_candles(rows, "1h", now=FUTURE)
    assert frame.loc[0, "open"] == 10
    assert frame.loc[0, "close"] == 11
    assert frame.loc[0, "high"] == 15
    assert frame.loc[0, "low"] == 9
    assert frame.loc[0, "amount"] == 1000


def test_coinbase_column_order_and_sort():
    rows = [
        [1_700_003_600, 10, 15, 11, 12, 4],
        [1_700_000_000, 9, 14, 10, 11, 5],
    ]
    frame = parse_coinbase_candles(rows, "1h", now=FUTURE)
    assert list(frame["close"]) == [11, 12]
    assert frame.loc[0, "low"] == 9
    assert frame.loc[0, "high"] == 14
    assert frame.loc[0, "amount"] == 55


def test_inverted_high_low_is_repaired():
    rows = [[1_700_000_000_000, "10", "8", "12", "11", "1", 1, "11"]]
    frame = parse_binance_klines(rows, "1h", now=FUTURE)
    assert frame.loc[0, "high"] >= frame.loc[0, "close"]
    assert frame.loc[0, "low"] <= frame.loc[0, "open"]
    assert PAST < frame.loc[0, "timestamps"]
