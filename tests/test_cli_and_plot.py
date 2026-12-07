import inspect
from pathlib import Path

import pandas as pd
import pytest

from kronos_analysis.cli import build_parser
from kronos_analysis.plotting import plot_forecast
from kronos_analysis.report import build_forecast_payload
from kronos_analysis.summary import forecast_from_paths
from kronos_analysis.vendor_loader import load_kronos_modules


def test_predict_parser_matches_the_documented_command():
    args = build_parser().parse_args(
        ["predict", "--symbol", "BTC/USDT", "--timeframe", "1h", "--pred-len", "24"]
    )
    assert args.command == "predict"
    assert args.symbol == "BTC/USDT"
    assert args.timeframe == "1h"
    assert args.pred_len == 24
    assert args.model == "small"
    assert args.lookback == 400
    assert args.samples == 8
    assert args.device == "auto"


def test_backtest_parser_defaults():
    args = build_parser().parse_args(["backtest", "--symbol", "ETH/USDT", "--timeframe", "4h"])
    assert args.windows == 3
    assert args.pred_len == 12
    assert args.lookback == 256
    assert args.samples == 1
    assert args.stride is None


def test_vendor_exposes_path_sampling_and_the_mit_notice():
    modules = load_kronos_modules()
    assert hasattr(modules.KronosPredictor, "predict_paths")
    signature = inspect.signature(modules.auto_regressive_inference)
    assert "return_samples" in signature.parameters
    license_text = (Path(__file__).resolve().parents[1] / "third_party" / "kronos" / "LICENSE").read_text(
        encoding="utf-8"
    )
    assert "MIT License" in license_text
    assert "Copyright (c) 2025 ShiYu" in license_text


def test_plot_and_json_round_trip(tmp_path: Path):
    paths = [
        [[10, 11, 9, 10.5, 1, 10], [10.5, 12, 10, 11.5, 1, 11]],
        [[10, 11, 9, 10.4, 2, 20], [10.4, 11, 9.5, 10.2, 2, 20]],
    ]
    stamps = ["2024-01-02T00:00:00Z", "2024-01-02T01:00:00Z"]
    forecast, summary = forecast_from_paths(paths, stamps, last_close=10.0)
    history = pd.DataFrame(
        {
            "timestamps": pd.to_datetime(["2024-01-01T22:00:00Z", "2024-01-01T23:00:00Z"], utc=True),
            "open": [9.5, 9.8],
            "high": [10.2, 10.4],
            "low": [9.4, 9.6],
            "close": [9.8, 10.0],
            "volume": [1, 1],
            "amount": [10, 10],
        }
    )
    chart = tmp_path / "chart.png"
    plot_forecast(history, forecast, summary, chart, title="TEST 1h")
    assert chart.stat().st_size > 5_000

    payload = build_forecast_payload(
        symbol="TEST/USD",
        timeframe="1h",
        market="crypto",
        source="fixture",
        model_id="NeoQuasar/Kronos-small",
        tokenizer_id="NeoQuasar/Kronos-Tokenizer-base",
        device="cpu",
        lookback=2,
        max_context=512,
        history=history,
        forecast=forecast,
        summary=summary,
        temperature=1.0,
        top_p=0.9,
        top_k=0,
        seed=42,
        elapsed_seconds=1.25,
    )
    assert payload["summary"]["direction"] in {"up", "down", "flat"}
    assert payload["disclaimer"]
    assert payload["disclaimer_zh"]
    assert len(payload["forecast"]) == 2
    assert payload["forecast"][0]["close_lower"] <= payload["forecast"][0]["close"]
    assert "投资建议" in payload["disclaimer_zh"]


def test_parser_rejects_unknown_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["predict"])
