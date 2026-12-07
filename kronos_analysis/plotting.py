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


def plot_model_paths(history: pd.DataFrame, paths: dict[str, np.ndarray], timestamps, path: str | Path, title: str) -> Path:
    """History close plus one line per model path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    visible = history.tail(160).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12.2, 6.2), dpi=140)
    x_hist = np.arange(len(visible))
    ax.plot(x_hist, visible["close"].to_numpy(dtype=float), color="#37474f", linewidth=1.2, label="history close")
    x_fut = np.arange(len(visible) - 1, len(visible) - 1 + 1 + len(next(iter(paths.values()))))
    for name, series in paths.items():
        series = np.asarray(series, dtype=float)
        y = np.concatenate([[float(visible["close"].iloc[-1])], series])
        ax.plot(x_fut[: len(y)], y, linewidth=1.4, label=name)
    ax.axvline(len(visible) - 0.5, color="#616161", linestyle="--", linewidth=1)
    ax.set_title(title, loc="left")
    ax.set_ylabel("close")
    ax.grid(True, axis="y", color="#e0e0e0")
    ax.legend(loc="best", fontsize=8, frameon=False, ncol=2)
    fig.text(0.01, 0.01, DISCLAIMER, fontsize=7, color="#78909c")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_comparison_heatmaps(payload: dict, path: str | Path) -> Path:
    """Horizon skill and direction accuracy for every model and series."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    series = payload["series"]
    row_labels = [f"{item['symbol']} {item['timeframe']}" for item in series]
    column_names: list[str] = []
    for item in series:
        for name in list(item["models"]) + [f"ensemble:{name}" for name in item["ensemble"]]:
            if name not in column_names:
                column_names.append(name)
    skill = np.full((len(series), len(column_names)), np.nan)
    accuracy = np.full_like(skill, np.nan)
    for row, item in enumerate(series):
        cells = dict(item["models"])
        cells.update({f"ensemble:{name}": metrics for name, metrics in item["ensemble"].items()})
        for name, metrics in cells.items():
            col = column_names.index(name)
            value = metrics.get("horizon_mae_skill")
            skill[row, col] = np.nan if value is None else value
            accuracy[row, col] = metrics.get("horizon_direction_accuracy", np.nan)

    fig, axes = plt.subplots(2, 1, figsize=(max(12, len(column_names) * 0.95), max(6.5, len(row_labels) * 0.7 + 3)))
    _draw_heatmap(
        axes[0],
        skill,
        row_labels,
        column_names,
        "Horizon MAE skill vs last-close flat (above 0 means closer than a flat close)",
        center=0.0,
        cmap="RdYlGn",
        fmt="{:.2f}",
    )
    _draw_heatmap(
        axes[1],
        accuracy,
        row_labels,
        column_names,
        "Horizon direction accuracy (0.50 is a coin flip; not the same as beating always-up)",
        center=0.5,
        cmap="RdYlGn",
        fmt="{:.0%}",
        vmin=0.3,
        vmax=0.7,
    )
    fig.suptitle("Walk-forward comparison. Not financial advice.", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_stack_report(payload: dict, path: str | Path) -> Path:
    """Skill of the stack versus the two benchmarks, and the coverage curve."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    series = payload["series"]
    labels = [f"{item['symbol']} {item['timeframe']}" for item in series]
    names = ["timestral-28m", "simple_mean", "stack price", "stack news"]
    skill = np.full((len(series), len(names)), np.nan)
    for row, item in enumerate(series):
        skill[row, 0] = _skill(item["references"]["timestral-28m"]["test"])
        skill[row, 1] = _skill(item["references"]["simple_mean"]["test"])
        skill[row, 2] = _skill(item["stacks"]["price"]["test"])
        skill[row, 3] = _skill(item["stacks"]["news"]["test"])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    _draw_heatmap(
        axes[0],
        skill,
        labels,
        names,
        "Test horizon skill vs flat (above 0 is closer than last close)",
        center=0.0,
        cmap="RdYlGn",
        fmt="{:.3f}",
    )
    for item in series:
        curve = item["stacks"]["news"]["test"]["coverage_curve"]
        axes[1].plot(
            [row["fraction"] for row in curve],
            [row["horizon_direction_accuracy"] for row in curve],
            marker="o",
            label=f"{item['symbol']} {item['timeframe']}",
        )
    axes[1].axhline(0.5, color="#78909c", linestyle="--", linewidth=1)
    axes[1].axhline(0.8, color="#c62828", linestyle=":", linewidth=1)
    axes[1].set_xlabel("most confident fraction")
    axes[1].set_ylabel("direction accuracy")
    axes[1].set_title("News stack, test set. Dotted line is 80%.")
    axes[1].set_ylim(0.2, 0.9)
    axes[1].legend(fontsize=7, frameon=False)
    axes[1].grid(True, color="#eeeeee")
    fig.suptitle("Stacked ridge. Not financial advice.", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_x_ablation(payload: dict, path: str | Path) -> Path:
    """Test skill for Timestral, the simple mean, and the three X ridge variants."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    series = payload["series"]
    labels = [f"{item['symbol']} {item['timeframe']}" for item in series]
    names = ["timestral", "simple mean", "price", "price+X", "price+X+news"]
    skill = np.full((len(series), len(names)), np.nan)
    keys = (
        ("references", "timestral-28m"),
        ("references", "simple_mean"),
        ("stacks", "price"),
        ("stacks", "x"),
        ("stacks", "x_news"),
    )
    for row, item in enumerate(series):
        for col, (group, name) in enumerate(keys):
            skill[row, col] = _skill(item[group][name]["test"])
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    _draw_heatmap(
        ax,
        skill,
        labels,
        names,
        "Test horizon skill vs flat on the X-covered windows (above 0 beats a flat close)",
        center=0.0,
        cmap="RdYlGn",
        fmt="{:.3f}",
    )
    fig.suptitle("X sentiment ablation. Not financial advice.", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_timestral_upgrades(payload: dict, path: str | Path) -> Path:
    """Test and hold-out horizon skill for every Timestral variant."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    series = payload["series"]
    labels = [f"{item['symbol']} {item['timeframe']}" for item in series]
    names = list(series[0]["variants"])
    fig, axes = plt.subplots(2, 1, figsize=(max(12, len(names) * 1.15), 7.2))
    for axis, split, title in (
        (axes[0], "test", "120-window test skill vs flat (above 0 beats a flat close)"),
        (axes[1], "holdout", "24-window hold-out skill vs flat"),
    ):
        skill = np.full((len(series), len(names)), np.nan)
        for row, item in enumerate(series):
            for col, name in enumerate(names):
                skill[row, col] = _skill(item["variants"][name][split])
        _draw_heatmap(axis, skill, labels, names, title, center=0.0, cmap="RdYlGn", fmt="{:.3f}")
    adopted = payload.get("adoption", {}).get("adopted")
    fig.suptitle(f"Timestral upgrades. Adopted: {adopted or 'none'}. Not financial advice.", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _skill(block: dict):
    value = block["scores"]["horizon_mae_skill"]
    return np.nan if value is None else value


def _draw_heatmap(ax, values, row_labels, column_names, title, center, cmap, fmt, vmin=None, vmax=None):
    finite = values[np.isfinite(values)]
    if vmin is None:
        span = float(np.nanmax(np.abs(finite))) if len(finite) else 1.0
        span = max(span, 0.05)
        vmin, vmax = center - span, center + span
    image = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(column_names)))
    ax.set_xticklabels(column_names, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8)
    ax.set_title(title, loc="left", fontsize=10)
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            label = "—" if not np.isfinite(value) else fmt.format(value)
            ax.text(col, row, label, ha="center", va="center", fontsize=7, color="#212121")
    ax.figure.colorbar(image, ax=ax, fraction=0.02, pad=0.02)
