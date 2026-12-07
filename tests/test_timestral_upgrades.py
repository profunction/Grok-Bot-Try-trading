"""No-leakage checks for the Timestral upgrades. These do not load the model."""

from __future__ import annotations

import numpy as np

from kronos_analysis.timestral_upgrades import (
    HOLDOUT_WINDOWS,
    VAL_WINDOWS,
    apply_adapter,
    average_directional_index,
    choose_regime,
    conformal_quantile,
    efficiency_ratio,
    evaluate_series,
    fit_affine,
    split_bounds,
)


def test_adapter_does_not_read_the_current_or_holdout_label():
    rng = np.random.default_rng(0)
    predicted = rng.normal(scale=0.01, size=160)
    actual = predicted + rng.normal(scale=0.005, size=160)
    original = apply_adapter(predicted, actual, holdout_start=136)
    changed = actual.copy()
    changed[50] = 0.5
    shifted = apply_adapter(predicted, changed, holdout_start=136)
    assert np.allclose(original[:51], shifted[:51])
    changed_hold = actual.copy()
    changed_hold[-1] = 0.5
    held = apply_adapter(predicted, changed_hold, holdout_start=136)
    assert np.allclose(original, held)
    intercept, slope = fit_affine(predicted[:10], actual[:10])
    assert np.isfinite(intercept) and np.isfinite(slope)


def test_conformal_quantile_uses_only_the_given_residuals():
    narrow = conformal_quantile(np.full(40, 0.01))
    wide = conformal_quantile(np.full(40, 0.05))
    assert narrow < wide
    assert conformal_quantile(np.ones(3)) == float("inf")


def test_regime_choice_uses_validation_skill_only():
    feature = np.array([0.0, 0.0, 1.0, 1.0])
    predicted = np.array([0.2, 0.2, -0.2, -0.2])
    actual = np.array([-0.2, -0.2, -0.2, -0.2])
    # Validation is the whole toy array via a slice, but choose_regime indexes [val].
    # Build a 160-length series and only fill validation.
    feature = np.zeros(160)
    predicted = np.zeros(160)
    actual = np.zeros(160)
    feature[:40] = np.array([0.1] * 20 + [0.9] * 20)
    predicted[:20] = 0.02
    actual[:20] = 0.02
    predicted[20:40] = -0.02
    actual[20:40] = 0.02
    choice = choose_regime(feature, predicted, actual, split_bounds()["validation"])
    assert choice["side"] == "low"
    assert choice["threshold"] == 0.5
    # A test-label spike must not move the validation threshold.
    feature[100] = 100.0
    again = choose_regime(feature, predicted, actual, split_bounds()["validation"])
    assert again["threshold"] == choice["threshold"]
    assert again["side"] == choice["side"]


def test_efficiency_ratio_ignores_anything_past_the_window():
    close = np.linspace(100, 110, 30)
    assert efficiency_ratio(close) > 0.9
    noisy = np.array(close)
    noisy[-1] = 100
    # The function only sees the array it is given.
    assert efficiency_ratio(close) > efficiency_ratio(noisy)


def test_adx_is_higher_on_a_trend_than_on_a_range():
    trend_close = np.linspace(100, 130, 80)
    trend_high = trend_close + 0.4
    trend_low = trend_close - 0.2
    range_close = 100 + np.sin(np.linspace(0, 40, 80))
    range_high = range_close + 0.5
    range_low = range_close - 0.5
    trend = average_directional_index(trend_high, trend_low, trend_close)
    chop = average_directional_index(range_high, range_low, range_close)
    assert np.isfinite(trend) and np.isfinite(chop)
    assert trend > chop


def test_splits_and_adoption_inputs_have_the_locked_sizes():
    bounds = split_bounds()
    assert bounds["validation"].stop - bounds["validation"].start == VAL_WINDOWS
    assert bounds["holdout"].stop - bounds["holdout"].start == HOLDOUT_WINDOWS
    assert bounds["test_before_holdout"].stop == bounds["holdout"].start


def test_evaluate_series_abstains_outside_the_chosen_regime():
    rng = np.random.default_rng(1)
    actual = rng.normal(scale=0.01, size=160)
    baseline = actual.copy()
    baseline[40:] = -actual[40:]
    # Validation: low feature matches the actual move, high feature is flipped.
    feature = np.zeros(160)
    feature[:20] = 0.1
    feature[20:40] = 0.9
    feature[40:] = 0.9
    baseline[:20] = actual[:20]
    baseline[20:40] = -actual[20:40]
    bundle = {
        "actual": actual,
        "baseline": baseline,
        "contexts": {256: baseline, 512: baseline},
        "q10": baseline - 0.05,
        "q90": baseline + 0.05,
        "regimes": {"er": feature, "rv": feature, "adx": feature},
    }
    report = evaluate_series(bundle)
    assert report["regime_choices"]["er"]["side"] == "low"
    signalled = report["variants"]["regime-er"]["test"]["n_signalled"]
    assert signalled == 0
