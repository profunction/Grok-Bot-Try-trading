import numpy as np
import pytest

from kronos_analysis.summary import evaluate_windows, forecast_from_paths, summarize_closes


def test_direction_percent_and_wide_band_confidence():
    closes = np.array(
        [
            [100.0, 101.0],
            [100.0, 200.0],
        ]
    )
    summary = summarize_closes(closes, last_close=100.0)
    assert summary["direction"] == "up"
    assert summary["expected_pct_change"] == pytest.approx(50.5)
    assert summary["sample_agreement"] == pytest.approx(1.0)
    assert summary["confidence"] == pytest.approx(0.0)
    assert summary["horizon_close_lower"] <= summary["horizon_close_median"] <= summary["horizon_close_upper"]


def test_single_sample_has_no_confidence():
    summary = summarize_closes(np.array([[100.0, 110.0]]), last_close=100.0)
    assert summary["direction"] == "up"
    assert summary["expected_pct_change"] == pytest.approx(10.0)
    assert summary["confidence"] is None


def test_down_move_and_tight_agreement():
    closes = np.array(
        [
            [100.0, 99.0],
            [100.0, 98.8],
            [100.0, 99.1],
            [100.0, 99.2],
        ]
    )
    summary = summarize_closes(closes, last_close=100.0)
    assert summary["direction"] == "down"
    assert summary["confidence"] is not None
    assert summary["confidence"] > 0.9


def test_median_candle_repairs_high_and_low():
    paths = np.zeros((2, 1, 6))
    paths[:, 0, 0] = 10  # open
    paths[:, 0, 1] = 1  # high, inconsistent
    paths[:, 0, 2] = 50  # low, inconsistent
    paths[:, 0, 3] = 12  # close
    paths[:, 0, 4] = 3
    paths[:, 0, 5] = -4
    frame, summary = forecast_from_paths(
        paths,
        timestamps=["2024-01-02T00:00:00Z"],
        last_close=10.0,
    )
    row = frame.iloc[0]
    assert row["high"] >= max(row["open"], row["close"])
    assert row["low"] <= min(row["open"], row["close"])
    assert row["volume"] == pytest.approx(3)
    assert row["amount"] == pytest.approx(0)
    assert summary["direction"] == "up"


def test_backtest_metrics_against_persistence():
    windows = [
        {
            "last_close": 100.0,
            "pred_close": [101.0, 103.0],
            "actual_close": [102.0, 104.0],
        },
        {
            "last_close": 50.0,
            "pred_close": [49.0, 48.0],
            "actual_close": [51.0, 52.0],
        },
    ]
    metrics = evaluate_windows(windows)
    assert metrics["n_windows"] == 2
    assert metrics["horizon_direction_correct"] == 1
    assert metrics["horizon_direction_accuracy"] == pytest.approx(0.5)
    # Path errors: |101-102|, |103-104|, |49-51|, |48-52| -> 1, 1, 2, 4. Mean 2.
    assert metrics["path_mae"] == pytest.approx(2.0)
    # Persistence path errors: 2, 4, 1, 2. Mean 2.25.
    assert metrics["persistence_path_mae"] == pytest.approx(2.25)
    assert metrics["path_mae_skill"] == pytest.approx(1 - 2.0 / 2.25)
    # Horizon model |103-104| and |48-52| -> 1 and 4, mean 2.5
    assert metrics["horizon_mae"] == pytest.approx(2.5)
    # Persistence horizon |100-104| and |50-52| -> 4 and 2, mean 3
    assert metrics["persistence_horizon_mae"] == pytest.approx(3.0)
    assert metrics["horizon_mae_skill"] == pytest.approx(1 - 2.5 / 3.0)
    assert metrics["window_directions"][0]["direction_correct"] is True
    assert metrics["window_directions"][1]["pred_direction"] == "down"
    assert metrics["window_directions"][1]["actual_direction"] == "up"


def test_evaluate_windows_rejects_empty_input():
    with pytest.raises(ValueError):
        evaluate_windows([])
