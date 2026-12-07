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


def plot_vol_study(payload: dict, series: dict, path: str | Path) -> Path:
    symbols = list(payload["results"])
    fig, axes = plt.subplots(3, len(symbols), figsize=(5.2 * len(symbols), 10.5), squeeze=False)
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
        ax.legend(fontsize=8, loc="upper left")

        ax = axes[1][col]
        for key, label, color in (
            ("buy_hold", "buy & hold", GREY),
            ("constant", f"constant {result['constant_exposure']['weight']:.2f}", ORANGE),
            ("strategy", f"vol target ({chosen})", BLUE),
        ):
            equity = np.cumprod(1 + np.nan_to_num(data[key]))
            ax.plot(days, equity, color=color, linewidth=1.1, label=label)
        ax.set_yscale("log")
        sharpe = result["sharpe_vs_buy_hold"]
        ax.set_title(
            f"Equity, 10 bps costs. Sharpe diff {sharpe['diff']:+.2f} "
            f"[{sharpe['ci95'][0]:+.2f}, {sharpe['ci95'][1]:+.2f}]",
            fontsize=10,
        )
        ax.legend(fontsize=8, loc="lower left")

        ax = axes[2][col]
        for key, color in (("buy_hold", GREY), ("constant", ORANGE), ("strategy", BLUE)):
            ax.plot(days, drawdown_curve(data[key]) * 100, color=color, linewidth=1.0)
        ax.set_title(
            "Drawdown %: hold {:.0f}, const {:.0f}, target {:.0f}".format(
                result["buy_hold"]["max_drawdown"] * 100,
                result["constant_exposure"]["max_drawdown"] * 100,
                result["sizing"][chosen]["performance"]["max_drawdown"] * 100,
            ),
            fontsize=10,
        )
        ax.set_ylabel("%")
    for ax in axes.flat:
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        ax.grid(alpha=0.25)
    fig.suptitle("Volatility forecasts and long-only vol targeting, test block. Not investment advice.", fontsize=11)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
