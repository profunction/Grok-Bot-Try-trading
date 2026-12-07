import math

import numpy as np
import pandas as pd
import pytest

from kronos_analysis.vol import models
from kronos_analysis.vol.realized import daily_realized
from kronos_analysis.vol.risk import risk_readout
from kronos_analysis.vol.study import diebold_mariano, qlike, run_sizing, target_weights, trend_score


def _hourly(days: int, seed: int = 0, start: str = "2024-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 24
    # Slowly changing volatility so the forecasters have something to find.
    sigma = 0.004 * np.exp(0.5 * np.sin(np.arange(n) / (24 * 20)))
    returns = rng.standard_normal(n) * sigma
    close = 100 * np.exp(np.cumsum(returns))
    stamps = pd.date_range(start, periods=n, freq="h", tz="UTC")
    opens = np.concatenate([[100.0], close[:-1]])
    wiggle = np.abs(rng.standard_normal(n)) * sigma * close
    return pd.DataFrame(
        {
            "timestamps": stamps,
            "open": opens,
            "high": np.maximum(opens, close) + wiggle,
            "low": np.minimum(opens, close) - wiggle,
            "close": close,
        }
    )


def test_daily_realized_sums_squared_hourly_returns():
    frame = _hourly(5)
    daily = daily_realized(frame)
    log_close = np.log(frame["close"].to_numpy())
    # Day 2 bars are rows 24 .. 47. The return into row k is diff index k - 1.
    day2 = np.diff(log_close)[23:47]
    assert daily.loc["2024-01-02", "rv"] == pytest.approx(float(np.sum(day2**2)))
    assert daily.loc["2024-01-02", "rv"] == pytest.approx(
        daily.loc["2024-01-02", "rs_neg"] + daily.loc["2024-01-02", "rs_pos"]
    )
    assert daily.loc["2024-01-03", "ret"] == pytest.approx(
        math.log(frame["close"].iloc[71] / frame["close"].iloc[47])
    )


def test_daily_realized_drops_thin_days():
    frame = _hourly(4).drop(index=range(30, 40))
    daily = daily_realized(frame)
    assert np.isnan(daily.loc["2024-01-02", "rv"])
    assert np.isnan(daily.loc["2024-01-03", "ret"])


def test_target_variance_is_the_next_h_days():
    rv = np.arange(1.0, 11.0)
    y = models.target_variance(rv, 3)
    assert y[0] == pytest.approx((2 + 3 + 4) / 3)
    assert np.isnan(y[-3:]).all()


@pytest.mark.parametrize("name", ["har", "shar", "har_gk", "har_full", "garch", "ewma", "roll30"])
@pytest.mark.parametrize("h", [1, 7])
def test_forecasts_do_not_read_the_future(name, h):
    daily = daily_realized(_hourly(260, seed=3))
    cut = 200
    before = getattr(models, name)(daily, h)
    changed = daily.copy()
    changed.iloc[cut + 1 :, :] = changed.iloc[cut + 1 :, :] * 5.0
    after = getattr(models, name)(changed, h)
    np.testing.assert_allclose(before[: cut + 1], after[: cut + 1], equal_nan=True)


def test_har_beats_naive_on_persistent_volatility():
    daily = daily_realized(_hourly(500, seed=5))
    y = models.target_variance(daily["rv"].to_numpy(), 1)
    har = models.har(daily, 1)
    naive = models.naive(daily, 1)
    mask = ~np.isnan(har) & ~np.isnan(y)
    assert qlike(y[mask], har[mask]).mean() < qlike(y[mask], naive[mask]).mean()


def test_garch_recovers_persistence():
    rng = np.random.default_rng(11)
    omega, alpha, beta = 2e-6, 0.08, 0.9
    n = 3000
    r = np.empty(n)
    var = omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = math.sqrt(var) * rng.standard_normal()
        var = omega + alpha * r[t] ** 2 + beta * var
    fitted = models.fit_garch(r)
    assert fitted[1] + fitted[2] == pytest.approx(alpha + beta, abs=0.05)


def test_qlike_is_zero_only_at_the_truth():
    assert qlike(np.array([2.0]), np.array([2.0]))[0] == pytest.approx(0.0)
    assert qlike(np.array([2.0]), np.array([1.0]))[0] > 0
    assert qlike(np.array([2.0]), np.array([4.0]))[0] > 0


def test_diebold_mariano_sign():
    rng = np.random.default_rng(0)
    worse = rng.random(500) + 0.2
    better = worse - 0.1
    result = diebold_mariano(better, worse, 5)
    assert result["stat"] < 0 and result["p"] < 0.01


def test_sizing_uses_the_weight_set_before_the_return():
    returns = np.log(np.array([1.10, 0.90, 1.05]))
    desired = np.array([0.5, 0.5, 0.0])
    sim = run_sizing(returns, desired, band=0.0, cost_bps=0.0)
    assert sim["weights"][0] == pytest.approx(0.5)
    assert sim["returns"][0] == pytest.approx(0.05)
    # After a +10% day a 50/50 book is 55/45; target 0.5 trades it back.
    assert sim["turnover"][1] == pytest.approx(0.55 / 1.05 - 0.5)
    assert sim["returns"][2] == pytest.approx(0.0)


def test_band_skips_small_rebalances_and_costs_are_charged():
    returns = np.zeros(3)
    sim = run_sizing(returns, np.array([1.0, 0.95, 0.5]), band=0.1, cost_bps=10.0)
    assert sim["turnover"].tolist() == pytest.approx([1.0, 0.0, 0.5])
    assert sim["returns"][0] == pytest.approx(-0.001)


def test_target_weight_is_capped():
    weights = target_weights(np.array([0.0001, 0.01]), target_ann=0.5, cap=1.0)
    assert weights[0] == 1.0
    assert weights[1] == pytest.approx(0.5 / math.sqrt(0.01 * 365))


def test_risk_readout_ignores_the_unfinished_day_and_sizes_by_risk():
    frame = _hourly(300, seed=9)
    now = frame["timestamps"].iloc[-1] - pd.Timedelta(hours=5)
    out = risk_readout(frame[frame["timestamps"] < now], "TEST/USDT", "synthetic", equity=10_000, risk_pct=1, now=now)
    assert out["as_of_day"] == str((now.floor("D") - pd.Timedelta(days=1)).date())
    size = out["size"]
    assert size["loss_at_stop"] <= 100.0 + 1e-6
    assert size["notional"] <= 10_000 * out["vol_target_weight"] + 1e-6
    assert out["stop"]["long_stop"] < out["last_close"] < out["stop"]["short_stop"]
    assert 0.0 <= out["trend"]["score"] <= 1.0
    assert out["trend_vol_weight"] == pytest.approx(out["trend"]["score"] * out["vol_target_weight"])


def test_garman_klass_column_is_built_from_the_range():
    frame = _hourly(3)
    daily = daily_realized(frame)
    day = frame.iloc[24:48]
    hl = np.log(day["high"] / day["low"])
    co = np.log(day["close"] / day["open"])
    expected = float(np.clip(0.5 * hl**2 - (2 * np.log(2) - 1) * co**2, 0, None).sum())
    assert daily.loc["2024-01-02", "gk"] == pytest.approx(expected)


def test_trend_score_votes_and_does_not_read_the_future():
    close = np.concatenate([np.linspace(100, 200, 150), np.linspace(200, 120, 50)])
    score = trend_score(close, lookbacks=(5, 20))
    assert np.isnan(score[19])
    assert score[149] == 1.0
    assert score[199] == 0.0
    changed = close.copy()
    changed[150:] = 1.0
    np.testing.assert_allclose(trend_score(changed, lookbacks=(5, 20))[:150], score[:150], equal_nan=True)


def _panel(days=6, coins=("A", "B")):
    from kronos_analysis.vol.portfolio import Panel

    k = len(coins)
    index = pd.date_range("2024-01-01", periods=days, freq="D", tz="UTC")
    return Panel(
        index,
        list(coins),
        np.full((days, k), 100.0),
        np.zeros((days, k)),
        np.tile(np.array([0.02, 0.04])[:k], (days, 1)),
        np.ones((days, k)),
        np.ones((days, k), dtype=bool),
        {},
    )


def test_portfolio_weights_are_inverse_vol_and_scaled_by_trend():
    from kronos_analysis.vol.portfolio import weights_for_day

    panel = _panel()
    w = weights_for_day(panel, 3, "trend_rp")
    assert w.tolist() == pytest.approx([2 / 3, 1 / 3])
    panel.trend[3] = [0.0, 1.0]
    w = weights_for_day(panel, 3, "trend_rp")
    assert w.tolist() == pytest.approx([0.0, 1 / 3])
    assert weights_for_day(panel, 3, "trend_rp_vt").sum() <= 1.0 + 1e-9


def test_portfolio_sells_a_coin_at_its_last_close_when_data_stops():
    from kronos_analysis.vol.portfolio import simulate

    panel = _panel(days=4)
    panel.ret[1] = [math.log(1.1), 0.0]
    panel.ret[2] = [np.nan, 0.0]  # A delisted after day 1
    desired = np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
    sim = simulate(panel, desired, np.array([1, 2, 3]), band=0.0, cost_bps=0.0)
    assert sim["returns"][0] == pytest.approx(0.05)
    assert sim["returns"][1] == pytest.approx(0.0)


def test_walk_forward_config_weights():
    from kronos_analysis.vol.optimize import Config, config_weights

    panel = _panel()
    trend = np.ones_like(panel.trend)
    trend[:, 1] = 2 / 3
    trends = {(1, 2, 3): trend}
    w_all = config_weights(panel, Config((1, 2, 3), "all", "ew", 0.02), trends)
    assert w_all[3].tolist() == pytest.approx([0.5, 0.0])
    w_frac = config_weights(panel, Config((1, 2, 3), "fraction", "iv", 0.02), trends)
    assert w_frac[3].tolist() == pytest.approx([2 / 3, 1 / 3 * 2 / 3])


def test_paper_book_trades_once_a_day_and_charges_fees(tmp_path):
    from kronos_analysis.vol.optimize import Config
    from kronos_analysis.vol.paper import run_paper

    config = Config((10, 30, 90), "all", "ew", 0.05)
    plan = {
        "as_of_day": "2026-12-06",
        "config": config.label,
        "coins": {"BTC": {"weight": 0.5, "price": 100.0}, "ETH": {"weight": 0.0, "price": 10.0}},
        "delisted_or_stale": [],
    }
    first = run_paper(tmp_path, 1000.0, config, target_payload=plan, now="2026-12-07T01:00Z")
    assert first["positions"]["BTC"]["units"] == pytest.approx(5.0)
    assert first["cash"] == pytest.approx(500.0 - 0.5)
    plan["coins"]["BTC"]["price"] = 110.0
    again = run_paper(tmp_path, 1000.0, config, target_payload=plan, now="2026-12-07T05:00Z")
    assert again["trades"] == [] and not again["rebalanced"]
    assert again["equity"] == pytest.approx(499.5 + 550.0)
    plan["as_of_day"] = "2026-12-07"
    plan["coins"]["BTC"]["weight"] = 0.0
    out = run_paper(tmp_path, 1000.0, config, target_payload=plan, now="2026-12-08T01:00Z")
    assert out["positions"] == {}
    assert out["cash"] == pytest.approx(499.5 + 550.0 - 0.55)
    assert (tmp_path / "trades.csv").read_text().count("\n") == 3
