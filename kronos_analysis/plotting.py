"""Candlestick history plus a forecast band, saved as a PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kronos_analysis import DISCLAIMER


def _box_price(value: float) -> str:
    magnitude = abs(float(value))
    if magnitude >= 1000:
        return f"{value:,.0f}"
    if magnitude >= 100:
        return f"{value:,.1f}"
    if magnitude >= 1:
        return f"{value:.3f}"
    return f"{value:.5f}"


def _draw_candles(ax, x_pos, frame: pd.DataFrame, width: float = 0.62) -> None:
    opens = frame["open"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    up = "#1b8a5a"
    down = "#d1495b"
    for i, xpos in enumerate(x_pos):
        color = up if closes[i] >= opens[i] else down
        ax.vlines(xpos, lows[i], highs[i], color=color, linewidth=1.0, zorder=2)
        bottom = min(opens[i], closes[i])
        height = abs(closes[i] - opens[i])
        if height == 0:
            height = max(abs(closes[i]) * 1e-5, 1e-8)
        ax.add_patch(
            plt.Rectangle(
                (xpos - width / 2, bottom),
                width,
                height,
                facecolor=color,
                edgecolor=color,
                linewidth=0.6,
                zorder=3,
            )
        )


def plot_forecast(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    summary: dict,
    path: str | Path,
    title: str,
    subtitle: str = "",
    max_history_bars: int = 160,
) -> Path:
    """Save a chart of recent candles, the median forecast, and the close band."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    visible = history.tail(max_history_bars).reset_index(drop=True)
    if len(visible) == 0 or len(forecast) == 0:
        raise ValueError("history and forecast must both be non-empty")

    hist_x = np.arange(len(visible))
    fut_x = np.arange(len(visible), len(visible) + len(forecast))
    last_close = float(visible["close"].iloc[-1])
    median = forecast["close"].to_numpy(dtype=float)
    lower = forecast["close_lower"].to_numpy(dtype=float)
    upper = forecast["close_upper"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(12.2, 6.4), dpi=140)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fbfbfb")
    _draw_candles(ax, hist_x, visible)
    ax.fill_between(
        fut_x,
        lower,
        upper,
        color="#90caf9",
        alpha=0.55,
        linewidth=0,
        label="close band",
        zorder=1,
    )
    ax.plot(
        [hist_x[-1], fut_x[0]],
        [last_close, median[0]],
        color="#1565c0",
        linewidth=1.8,
        zorder=4,
    )
    ax.plot(fut_x, median, color="#1565c0", linewidth=1.8, label="median close", zorder=4)
    ax.axvline(len(visible) - 0.5, color="#616161", linestyle="--", linewidth=1.0, label="forecast start")

    stamps = list(pd.to_datetime(visible["timestamps"], utc=True)) + list(
        pd.to_datetime(forecast["timestamps"], utc=True)
    )
    tick_count = 6
    indexes = np.linspace(0, len(stamps) - 1, tick_count, dtype=int)
    span = pd.to_datetime(visible["timestamps"].iloc[-1]) - pd.to_datetime(visible["timestamps"].iloc[0])
    fmt = "%m-%d %H:%M" if span <= pd.Timedelta(days=14) else "%Y-%m-%d"
    ax.set_xticks(indexes)
    ax.set_xticklabels([stamps[i].strftime(fmt) for i in indexes], rotation=0)

    prices = np.concatenate(
        [
            visible["low"].to_numpy(dtype=float),
            visible["high"].to_numpy(dtype=float),
            lower,
            upper,
        ]
    )
    pad = max((prices.max() - prices.min()) * 0.06, abs(prices.max()) * 0.002)
    ax.set_ylim(prices.min() - pad, prices.max() + pad)
    ax.set_xlim(-1, len(stamps))
    ax.grid(True, axis="y", color="#e0e0e0", linewidth=0.8)
    ax.grid(False, axis="x")
    ax.set_ylabel("price")
    ax.set_title(title, loc="left", fontsize=13, pad=12)
    if subtitle:
        ax.text(0.0, 1.01, subtitle, transform=ax.transAxes, fontsize=8.5, color="#546e7a")

    confidence = summary.get("confidence")
    confidence_text = "n/a (need ≥2 samples)" if confidence is None else f"{confidence:.2f}"
    direction = summary.get("direction", "?")
    pct = summary.get("expected_pct_change", float("nan"))
    box = (
        f"direction {direction}\n"
        f"expected {pct:+.2f}%\n"
        f"confidence {confidence_text}\n"
        f"horizon {_box_price(summary.get('horizon_close_median', float('nan')))}\n"
        f"band {_box_price(summary.get('horizon_close_lower', float('nan')))}"
        f" – {_box_price(summary.get('horizon_close_upper', float('nan')))}"
    )
    ax.text(
        0.015,
        0.97,
        box,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#cfd8dc", "alpha": 0.94},
        zorder=5,
    )
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.text(0.01, 0.01, DISCLAIMER, fontsize=7, color="#78909c")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
