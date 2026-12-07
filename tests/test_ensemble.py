import numpy as np
import pytest

from kronos_analysis.forecasting.classical import flat_path, mean_reversion_path, momentum_path
from kronos_analysis.forecasting.ensemble import (
    combine_paths,
    fit_simplex_weights,
    vote_directions,
)
from kronos_analysis.forecasting.metrics import score_close_forecasts, score_signed_positions
from kronos_analysis.forecasting.registry import expand_model_names, load_forecaster
from kronos_analysis.forecasting.runner import max_windows
from kronos_analysis.timeframes import walk_forward_slices


def test_model_aliases_and_moirai_is_reported_not_faked():
    assert expand_model_names(["kronos", "chronos"]) == ["kronos-small", "chronos-bolt-small"]
    assert "kronos-base" in expand_model_names(["all"])
    assert "timesfm" in expand_model_names(None)
    with pytest.raises(RuntimeError, match="uni2ts"):
        load_forecaster("moirai", "cpu")


def test_momentum_and_mean_reversion_directions():
    rising = np.linspace(100, 130, 40)
    assert momentum_path(rising, 4)[-1] > rising[-1]
    # A spike above a lower mean should be pulled back down.
    spiked = np.concatenate([np.full(30, 100.0), np.array([140.0])])
    assert mean_reversion_path(spiked, 4)[-1] < spiked[-1]
    assert np.allclose(flat_path(rising, 3), rising[-1])


def test_weights_use_only_the_rows_they_are_given_and_prefer_the_accurate_model():
    actual = np.array([110.0, 90.0, 120.0, 80.0, 105.0])
    perfect = actual.copy()
    useless = np.full_like(actual, 100.0)
    weights = fit_simplex_weights(np.column_stack([perfect, useless]), actual)
    assert weights[0] > 0.9
    assert weights.sum() == pytest.approx(1.0)
    assert np.all(weights >= -1e-8)


def test_validation_windows_are_the_earlier_origins():
    slices = walk_forward_slices(200, lookback=20, pred_len=5, n_windows=10, stride=5)
    n_val = 4
    assert slices[n_val - 1][1] < slices[n_val][1]
    assert max_windows(1216, 256, 6, 6) == 160


def test_median_ensemble_and_vote():
    paths = np.array(
        [
            [1.0, 3.0],
            [1.0, 5.0],
            [1.0, 4.0],
        ]
    )
    assert combine_paths(paths, None, "median").tolist() == [1.0, 4.0]
    # Two up, one down, around last=100.
    signs = vote_directions(
        np.array([100.0, 100.0]),
        np.array([[110.0, 90.0, 120.0], [80.0, 70.0, 60.0]]),
    )
    assert signs.tolist() == [1.0, -1.0]


def test_direction_test_and_trading_fees():
    last = np.full(100, 100.0)
    # Always predict +10 and the market rises 10: perfect direction, not a coin flip.
    pred = np.full((100, 2), 110.0)
    actual = np.full((100, 2), 110.0)
    scored = score_close_forecasts(last, pred, actual, fee_bps=8.0)
    assert scored["horizon_direction_accuracy"] == pytest.approx(1.0)
    assert scored["distinguishable_from_50pct"] is True
    assert scored["horizon_mae_skill"] == pytest.approx(1.0)
    # 10% gross per window, 8 bps fee. Compounded net is below gross.
    assert scored["cumulative_return_gross"] > scored["cumulative_return_net"] > 0

    coin = score_close_forecasts(
        np.full(40, 100.0),
        np.column_stack([np.full(40, 100.0), np.resize([110.0, 90.0], 40)]),
        np.column_stack([np.full(40, 100.0), np.resize([110.0, 90.0, 90.0, 110.0], 40)]),
        fee_bps=0.0,
    )
    assert coin["binomial_n"] == 40
    # A short that is wrong loses money.
    signed = score_signed_positions(np.array([100.0]), np.array([-1.0]), np.array([110.0]), fee_bps=0.0)
    assert signed["cumulative_return_gross"] == pytest.approx(-0.1)
    assert signed["path_mae"] is None


def test_compare_parser_defaults():
    from kronos_analysis.cli import build_parser

    args = build_parser().parse_args(["compare"])
    assert args.symbols == "BTC/USDT,SOL/USDT"
    assert args.timeframes == "1h,4h,1d"
    assert args.windows == 120
    assert args.val_windows == 40
    assert args.models == "all"
    assert "kronos-base" in expand_model_names(["all"])
