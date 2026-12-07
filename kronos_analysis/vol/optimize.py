"""Walk-forward parameter selection for the trend portfolio.

Picking the best parameters on the whole history and then reporting that
backtest is overfitting. Here the choice is remade every quarter using only the
days before that quarter, and only the next quarter is scored. The hindsight
pick (best on the whole test block) is reported next to it so the gap is visible.

Grid, fixed before the run (32 configurations):

- trend lookbacks: (10, 30, 90), (20, 60, 120), (30, 90, 180), (60, 120, 240) days
- signal: ``fraction`` (share of lookbacks up) or ``all`` (only when all are up)
- weighting: ``ew`` (equal) or ``iv`` (inverse HAR vol)
- rebalance band: 0.02 or 0.05

Selection: highest Sharpe on all completed days since the first eligible day,
net of 10 bps costs, re-chosen on the first day of each calendar quarter. The
first choice uses the year before the test block.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from kronos_analysis.vol.portfolio import (
    TEST_START,
    Panel,
    _periods,
    build_panel,
    sharpe_diff_bootstrap,
    simulate,
    weights_for_day,
)
from kronos_analysis.vol.study import _sharpe, performance, trend_score

LOOKBACK_SETS = ((10, 30, 90), (20, 60, 120), (30, 90, 180), (60, 120, 240))
SIGNALS = ("fraction", "all")
WEIGHTINGS = ("ew", "iv")
BANDS = (0.02, 0.05)
DEFAULT = ("20-60-120", "fraction", "iv", 0.02)


@dataclass(frozen=True)
class Config:
    lookbacks: tuple[int, ...]
    signal: str
    weighting: str
    band: float

    @property
    def key(self) -> tuple:
        return ("-".join(map(str, self.lookbacks)), self.signal, self.weighting, self.band)

    @property
    def label(self) -> str:
        return f"{'-'.join(map(str, self.lookbacks))}/{self.signal}/{self.weighting}/band{self.band:g}"


def grid() -> list[Config]:
    return [Config(*combo) for combo in itertools.product(LOOKBACK_SETS, SIGNALS, WEIGHTINGS, BANDS)]


def trend_matrix(panel: Panel, lookbacks) -> np.ndarray:
    return np.column_stack([trend_score(panel.close[:, j], lookbacks) for j in range(len(panel.coins))])


def config_weights(panel: Panel, config: Config, trends: dict) -> np.ndarray:
    """Target weights for every day (row ``i`` = decided at the end of day ``i``)."""
    trend = trends[config.lookbacks]
    ok = panel.eligible & np.isfinite(trend)
    signal = np.where(ok, trend if config.signal == "fraction" else (trend >= 1.0).astype(float), 0.0)
    if config.weighting == "ew":
        base = ok / np.maximum(ok.sum(axis=1, keepdims=True), 1)
    else:
        inv = np.where(ok, 1.0 / np.where(ok, panel.vol, 1.0), 0.0)
        total = inv.sum(axis=1, keepdims=True)
        base = np.divide(inv, total, out=np.zeros_like(inv), where=total > 0)
    return base * signal


def quarter_starts(days: pd.DatetimeIndex, rows: np.ndarray) -> list[int]:
    """Positions in ``rows`` where a new calendar quarter starts (always includes 0)."""
    quarters = days[rows].tz_localize(None).to_period("Q")
    return [0] + [t for t in range(1, len(rows)) if quarters[t] != quarters[t - 1]]


def run_walk_forward(panel: Panel | None = None, refresh: bool = False) -> tuple[dict, dict]:
    panel = build_panel(refresh=refresh) if panel is None else panel
    configs = grid()
    trends = {lb: trend_matrix(panel, lb) for lb in LOOKBACK_SETS}
    first = int(np.flatnonzero(panel.eligible.any(axis=1))[0]) + 1
    all_rows = np.arange(first, len(panel.days))
    desired = {}
    full = {}
    for config in configs:
        weights = config_weights(panel, config, trends)
        desired[config] = weights[all_rows - 1]
        full[config] = simulate(panel, desired[config], all_rows, band=config.band)["returns"]

    test_mask = panel.days[all_rows] >= TEST_START
    test_rows = all_rows[test_mask]
    offset = int(np.flatnonzero(test_mask)[0])
    starts = quarter_starts(panel.days, test_rows)

    choices = []
    chosen_desired = np.zeros((len(test_rows), len(panel.coins)))
    chosen_band = np.zeros(len(test_rows))
    for n, start in enumerate(starts):
        stop = starts[n + 1] if n + 1 < len(starts) else len(test_rows)
        history = offset + start  # rows of all_rows strictly before this quarter
        scores = {config: _sharpe(full[config][:history]) for config in configs}
        best = max(configs, key=lambda c: scores[c])
        chosen_desired[start:stop] = desired[best][offset + start : offset + stop]
        chosen_band[start:stop] = best.band
        choices.append(
            {
                "quarter": str(panel.days[test_rows[start]].tz_localize(None).to_period("Q")),
                "config": best.label,
                "trailing_sharpe": float(scores[best]),
            }
        )
    walk = simulate(panel, chosen_desired, test_rows, band=chosen_band)

    by_test = {config: full[config][offset:] for config in configs}
    hindsight = max(configs, key=lambda c: _sharpe(by_test[c]))
    default = next(c for c in configs if c.key == DEFAULT)
    ew_hold = simulate(
        panel, np.vstack([weights_for_day(panel, day - 1, "ew_hold") for day in test_rows]), test_rows
    )["returns"]

    ranked = sorted(configs, key=lambda c: _sharpe(by_test[c]), reverse=True)
    sharpes = np.array([_sharpe(by_test[c]) for c in configs])
    periods = _periods(panel.days[test_rows])

    def block(returns):
        return {
            "performance": performance(returns),
            "periods": {label: performance(returns[mask]) for label, mask in periods.items() if mask.sum() > 30},
        }

    live_scores = {config: _sharpe(full[config]) for config in configs}
    live = max(configs, key=lambda c: live_scores[c])
    payload = {
        "schema_version": 1,
        "protocol": {
            "grid": {
                "lookbacks": [list(lb) for lb in LOOKBACK_SETS],
                "signals": list(SIGNALS),
                "weightings": list(WEIGHTINGS),
                "bands": list(BANDS),
            },
            "configs": len(configs),
            "selection": "highest trailing Sharpe, all days before the quarter, re-chosen each calendar quarter",
            "default": default.label,
        },
        "test_days": [str(panel.days[test_rows[0]].date()), str(panel.days[test_rows[-1]].date())],
        "walk_forward": {**block(walk["returns"]), "choices": choices},
        "default": {"config": default.label, **block(by_test[default])},
        "hindsight_best": {"config": hindsight.label, **block(by_test[hindsight])},
        "ew_hold": block(ew_hold),
        "test_sharpe_by_config": {c.label: float(_sharpe(by_test[c])) for c in ranked},
        "test_sharpe_spread": {
            "min": float(sharpes.min()),
            "median": float(np.median(sharpes)),
            "max": float(sharpes.max()),
        },
        "tests": {
            "walk_forward_vs_default": sharpe_diff_bootstrap(walk["returns"], by_test[default]),
            "walk_forward_vs_ew_hold": sharpe_diff_bootstrap(walk["returns"], ew_hold),
        },
        "live_config": {"config": live.label, **asdict(live), "full_history_sharpe": float(live_scores[live])},
        "note": "Switching configurations is simulated from the target weights, so its trading costs are included.",
    }
    series = {
        "days": panel.days[test_rows],
        "walk_forward": walk["returns"],
        "default": by_test[default],
        "hindsight": by_test[hindsight],
        "ew_hold": ew_hold,
    }
    return payload, series
