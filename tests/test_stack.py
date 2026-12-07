"""No-lookahead checks for the stacked meta-learner and the news join."""

from __future__ import annotations

import numpy as np
import pandas as pd

from kronos_analysis.stack.meta import (
    COVERAGE_FRACTIONS,
    coverage_curve,
    training_indices,
    walk_forward_predict,
)
from kronos_analysis.stack.news import asof_last, headlines_before, signed_sentiment
from kronos_analysis.stack.study import feature_matrix


def test_training_stops_before_the_window_being_scored():
    assert training_indices(16).tolist() == list(range(16))
    assert 16 not in training_indices(16)


def test_later_labels_do_not_change_earlier_predictions():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(160, 6))
    returns = rng.normal(scale=0.01, size=160)
    original = walk_forward_predict(features, returns)
    changed = returns.copy()
    changed[40] = 0.5
    shifted = walk_forward_predict(features, changed)
    # Window 40 is trained on rows 0..39, so its own label cannot move its forecast.
    assert np.allclose(original["mean"][:41], shifted["mean"][:41], equal_nan=True)
    # The hold-out model is fit before the hold-out, so the last label is unused.
    last_only = returns.copy()
    last_only[-1] = -0.5
    held = walk_forward_predict(features, last_only)
    assert np.allclose(original["mean"], held["mean"], equal_nan=True)


def test_coverage_curve_uses_the_prelisted_fractions():
    confidence = np.linspace(0, 1, 120)
    predicted = np.ones(120)
    actual = np.ones(120)
    curve = coverage_curve(confidence, predicted, actual)
    assert [row["fraction"] for row in curve] == list(COVERAGE_FRACTIONS)
    assert [row["n_signals"] for row in curve] == [120, 60, 30, 12, 6]


def test_headline_after_the_origin_is_excluded():
    origin = pd.Timestamp("2026-12-01T12:00:00Z")
    headlines = pd.DataFrame(
        {
            "published": pd.to_datetime(
                ["2026-12-01T11:00:00Z", "2026-12-01T12:00:01Z"], utc=True
            ),
            "title": ["known", "future"],
        }
    )
    kept = headlines_before(origin, headlines, pd.Timedelta(hours=24))
    assert kept["title"].tolist() == ["known"]


def test_same_day_fear_and_greed_is_not_visible_yet():
    origin = pd.Timestamp("2026-12-05T15:00:00Z")
    fear = pd.DataFrame(
        {
            "published": pd.to_datetime(["2026-12-04T00:00:00Z", "2026-12-05T00:00:00Z"], utc=True),
            "fear_greed": [20.0, 80.0],
        }
    )
    assert asof_last(origin, fear, "fear_greed", pd.Timedelta(days=1)) == 20.0


def test_lagged_model_error_uses_the_previous_window_only():
    windows = [
        {
            "base_returns": {"flat": 0.0},
            "actual_return": 0.1,
            "regime": {},
            "news": {},
        },
        {
            "base_returns": {"flat": 0.2},
            "actual_return": -0.3,
            "regime": {},
            "news": {},
        },
    ]
    matrix = feature_matrix(windows, ["pred_flat", "lag_err_flat"])
    assert matrix[0, 1] != matrix[0, 1]  # missing, not zero
    assert matrix[1, 1] == abs(0.0 - 0.1)
    assert matrix[1, 0] == 0.2


def test_headline_count_accepts_an_empty_frame():
    from kronos_analysis.stack.study import _headline_count

    context = {"headlines": {"BTC": pd.DataFrame(columns=["published", "title"])}}
    assert _headline_count(context, "BTC/USDT") == 0
    assert _headline_count({"headlines": {}}, "BTC/USDT") == 0


def test_signed_sentiment_labels():
    assert signed_sentiment("Bullish", 0.9) == 0.9
    assert signed_sentiment("LABEL_0", 0.7) == -0.7
    assert signed_sentiment("neutral", 0.6) == 0.0
