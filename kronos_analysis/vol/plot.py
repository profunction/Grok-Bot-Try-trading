"""One figure for the volatility study: forecasts, equity, drawdown."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kronos_analysis.vol.study import drawdown_curve

BLUE = "#2a6fdb"
ORANGE = "#e08a1e"
GREY = "#8a8f98"
GREEN = "#1b8a5a"
PURPLE = "#7a4fc9"
LINES = (
    ("buy_hold", "buy & hold", GREY),
    ("strategy", "vol target", BLUE),
    ("trend", "trend", ORANGE),
    ("trend_vol_target", "trend x vol target", PURPLE),
)


def plot_vol_study(payload: dict, series: dict, path: str | Path) -> Path:
    symbols = list(payload["results"])
    fig, axes = plt.subplots(3, len(symbols), figsize=(5.4 * len(symbols), 11), squeeze=False)
    for col, symbol in enumerate(symbols):
        result = payload["results"][symbol]
        data = series[symbol]
        days = pd.DatetimeIndex(data["days"])
        chosen = result["chosen_model"]
        score = result["forecast_scores"]["h1"]["test"]["models"][chosen]
        dm = score["dm_qlike_vs_roll30"] or {}

        ax = axes[0][col]
        realized = pd.Series(data["realized_ann_vol"] ** 2).rolling(7, min_periods=1).mean() ** 0.5
        ax.plot(days, realized, color=GREY, linewidth=1.0, label="realized (7d mean)")
        ax.plot(days, data["roll30_ann_vol"], color=ORANGE, linewidth=1.0, linestyle="--", label="roll30")
        ax.plot(days, data["forecast_ann_vol"], color=BLUE, linewidth=1.1, label=f"{chosen} forecast")
        p = dm.get("p")
        ax.set_title(
            f"{symbol} next-day vol\nQLIKE vs roll30 {score['qlike_skill_vs_roll30']:+.0%}"
            + (f", DM p={p:.1g}" if p is not None else ""),
            fontsize=10,
        )
        ax.set_ylabel("annualized vol")
        ax.set_ylim(0, float(np.nanquantile(data["forecast_ann_vol"], 0.995)) * 1.3)
        ax.legend(fontsize=8, loc="upper left")

        ax = axes[1][col]
        strategies = result["strategies"]
        for key, label, color in LINES:
            equity = np.cumprod(1 + np.nan_to_num(data[key]))
            name = "vol_target" if key == "strategy" else key
            sharpe = strategies[name]["performance"]["sharpe"]
            ax.plot(days, equity, color=color, linewidth=1.1, label=f"{label} (Sharpe {sharpe:.2f})")
        ax.set_yscale("log")
        diff = strategies["trend_vol_target"]["sharpe_vs_buy_hold"]
        ax.set_title(
            f"Equity, 10 bps costs. Trend x vol vs hold: Sharpe {diff['diff']:+.2f}\n"
            f"95% CI [{diff['ci95'][0]:+.2f}, {diff['ci95'][1]:+.2f}], one-sided p={diff['p_one_sided']:.2f}",
            fontsize=10,
        )
        ax.legend(fontsize=8, loc="lower left")

        ax = axes[2][col]
        for key, _, color in LINES:
            ax.plot(days, drawdown_curve(data[key]) * 100, color=color, linewidth=1.0)
        ax.set_title(
            "Max drawdown %: hold {:.0f}, vol {:.0f}, trend {:.0f}, both {:.0f}".format(
                *(strategies[name]["performance"]["max_drawdown"] * 100
                  for name in ("buy_hold", "vol_target", "trend", "trend_vol_target"))
            ),
            fontsize=10,
        )
        ax.set_ylabel("%")
    for ax in axes.flat:
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        ax.grid(alpha=0.25)
    fig.suptitle("Volatility forecasts, vol targeting and a trend filter, test block only. Not investment advice.", fontsize=11)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
