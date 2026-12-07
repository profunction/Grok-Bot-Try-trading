"""Command line for Kronos K-line forecasts and walk-forward checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kronos_analysis import DISCLAIMER, DISCLAIMER_ZH
from kronos_analysis.data import fetch_ohlcv
from kronos_analysis.engine import (
    MODELS,
    default_backtest_path,
    default_forecast_paths,
    load_predictor,
    resolve_device,
    run_backtest,
    run_forecast,
    set_seed,
)
from kronos_analysis.timeframes import SUPPORTED_TIMEFRAMES, clamp_lookback


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def _probability(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a number") from exc
    if not 0.0 < number <= 1.0:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return number


def _quantile(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a number") from exc
    if not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError("must be in [0, 1]")
    return number


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--symbol", required=True, help="BTC/USDT, SOL/USDT, AAPL, GC=F, ...")
    parser.add_argument(
        "--timeframe",
        default="1h",
        help=f"candle size ({', '.join(SUPPORTED_TIMEFRAMES)})",
    )
    parser.add_argument(
        "--market",
        default="auto",
        choices=["auto", "crypto", "equity"],
        help="auto treats BTC/USDT as crypto and AAPL or GC=F as equity",
    )
    parser.add_argument(
        "--source",
        default="auto",
        help="auto, binance, okx, kucoin, kraken, coinbase, or yfinance",
    )
    parser.add_argument(
        "--model",
        default="small",
        choices=sorted(MODELS),
        help="Kronos checkpoint. small is the CPU default",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, or mps")
    parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature T")
    parser.add_argument("--top-p", type=_probability, default=0.9, dest="top_p")
    parser.add_argument("--top-k", type=int, default=0, dest="top_k")
    parser.add_argument("--seed", type=int, default=42)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kronos_analysis",
        description=(
            "Forecast K-lines with Kronos and check the forecast against a "
            "last-close persistence baseline. Not financial advice."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    predict = sub.add_parser("predict", help="forecast the next N candles")
    _add_common(predict)
    predict.add_argument("--lookback", type=_positive_int, default=400)
    predict.add_argument("--pred-len", type=_positive_int, default=24, dest="pred_len")
    predict.add_argument("--samples", type=_positive_int, default=8, help="forecast paths")
    predict.add_argument("--lower-q", type=_quantile, default=0.1, dest="lower_q")
    predict.add_argument("--upper-q", type=_quantile, default=0.9, dest="upper_q")
    predict.add_argument("--chart-out", default=None, help="PNG path. Default: outputs/<symbol>_<tf>_forecast.png")
    predict.add_argument("--json-out", default=None, help="JSON path. Default: outputs/<symbol>_<tf>_forecast.json")
    predict.add_argument("--no-chart", action="store_true")
    predict.add_argument("--no-json", action="store_true")
    predict.add_argument("--print-json", action="store_true", help="also print the JSON document")
    predict.add_argument(
        "--models",
        default=None,
        help="comma-separated models, or all. Default keeps the single Kronos checkpoint from --model",
    )
    predict.add_argument(
        "--val-windows",
        type=_positive_int,
        default=24,
        help="earlier windows used only to fit ensemble weights",
    )

    backtest = sub.add_parser("backtest", help="walk-forward check versus last-close persistence")
    _add_common(backtest)
    backtest.add_argument("--lookback", type=_positive_int, default=256)
    backtest.add_argument("--pred-len", type=_positive_int, default=12, dest="pred_len")
    backtest.add_argument("--windows", type=_positive_int, default=3)
    backtest.add_argument(
        "--stride",
        type=_positive_int,
        default=None,
        help="bars between windows. Default: pred-len (non-overlapping)",
    )
    backtest.add_argument(
        "--samples",
        type=_positive_int,
        default=1,
        help="paths per window. The median close is the scored forecast",
    )
    backtest.add_argument("--json-out", default=None)
    backtest.add_argument("--no-json", action="store_true")
    backtest.add_argument("--print-json", action="store_true")
    backtest.add_argument("--verbose-sampling", action="store_true")

    compare = sub.add_parser("compare", help="walk-forward several models on several markets")
    compare.add_argument("--symbols", default="BTC/USDT,SOL/USDT")
    compare.add_argument("--timeframes", default="1h,4h,1d")
    compare.add_argument("--market", default="auto", choices=["auto", "crypto", "equity"])
    compare.add_argument("--source", default="auto")
    compare.add_argument("--models", default="all", help="comma list, or all")
    compare.add_argument("--lookback", type=_positive_int, default=256)
    compare.add_argument("--pred-len", type=_positive_int, default=6, dest="pred_len")
    compare.add_argument("--stride", type=_positive_int, default=6)
    compare.add_argument("--windows", type=_positive_int, default=120, help="test windows after validation")
    compare.add_argument("--val-windows", type=_positive_int, default=40, dest="val_windows")
    compare.add_argument("--device", default="auto")
    compare.add_argument("--seed", type=int, default=42)
    compare.add_argument("--temperature", type=float, default=1.0)
    compare.add_argument("--top-p", type=_probability, default=0.9, dest="top_p")
    compare.add_argument("--top-k", type=int, default=0, dest="top_k")
    compare.add_argument("--kronos-samples", type=_positive_int, default=1, dest="kronos_samples")
    compare.add_argument("--kronos-batch-size", type=_positive_int, default=4, dest="kronos_batch_size")
    compare.add_argument("--chronos-batch-size", type=_positive_int, default=32, dest="chronos_batch_size")
    compare.add_argument("--timesfm-batch-size", type=_positive_int, default=8, dest="timesfm_batch_size")
    compare.add_argument("--fee-bps", type=float, default=8.0, dest="fee_bps")
    compare.add_argument("--cache-dir", default="outputs/forecast_cache")
    compare.add_argument("--json-out", default="examples/model_comparison.json")
    compare.add_argument("--chart-out", default="examples/model_comparison.png")

    stack = sub.add_parser("stack", help="ridge stack with a news ablation on the cached forecasts")
    stack.add_argument("--cache-dir", default="outputs/forecast_cache")
    stack.add_argument("--json-out", default="examples/stack_comparison.json")
    stack.add_argument("--chart-out", default="examples/stack_comparison.png")

    xstack = sub.add_parser("xstack", help="ridge ablation on the lagged X-sentiment window")
    xstack.add_argument("--cache-dir", default="outputs/forecast_cache")
    xstack.add_argument("--json-out", default="examples/x_sentiment_comparison.json")
    xstack.add_argument("--chart-out", default="examples/x_sentiment_comparison.png")

    upgrades = sub.add_parser("timestral-upgrades", help="compare Timestral context, adapter, conformal, and regime gates")
    upgrades.add_argument("--cache-dir", default="outputs/forecast_cache")
    upgrades.add_argument("--json-out", default="examples/timestral_upgrades.json")
    upgrades.add_argument("--chart-out", default="examples/timestral_upgrades.png")

    signal = sub.add_parser("signal", help="latest combined signal, with news if a source responds")
    signal.add_argument("--symbol", default="BTC/USDT")
    signal.add_argument("--timeframe", default="1h")
    signal.add_argument("--cache-dir", default="outputs/forecast_cache")
    signal.add_argument("--device", default="cpu")
    signal.add_argument("--json-out", default=None)
    signal.add_argument("--forecaster", default="stack", choices=["stack", "timestral"])
    signal.add_argument("--variant", default="adopted", help="timestral variant, or adopted")
    signal.add_argument("--study", default="examples/timestral_upgrades.json")

    vol = sub.add_parser("vol-study", help="walk-forward volatility forecasts and vol-targeted sizing")
    vol.add_argument("--symbols", default="BTC/USDT,ETH/USDT,SOL/USDT")
    vol.add_argument("--refresh", action="store_true", help="re-download instead of using .cache/vol")
    vol.add_argument("--json-out", default="examples/vol_study.json")
    vol.add_argument("--chart-out", default="examples/vol_study.png")

    port = sub.add_parser("portfolio-study", help="trend + inverse-vol portfolio on the 2019 top-20 coins")
    port.add_argument("--refresh", action="store_true", help="re-download instead of using .cache/vol")
    port.add_argument("--json-out", default="examples/portfolio_study.json")
    port.add_argument("--chart-out", default="examples/portfolio_study.png")

    opt = sub.add_parser("optimize", help="walk-forward parameter choice for the 20-coin trend portfolio")
    opt.add_argument("--json-out", default="examples/walk_forward.json")
    opt.add_argument("--chart-out", default="examples/walk_forward.png")

    paper = sub.add_parser("paper", help="paper-trade the trend portfolio (no real orders)")
    paper.add_argument("--state-dir", default="outputs/paper")
    paper.add_argument("--capital", type=float, default=10_000.0, help="starting paper capital, first run only")
    paper.add_argument("--study", default="examples/walk_forward.json",
                       help="walk-forward result whose live_config is used")
    paper.add_argument("--force", action="store_true", help="rebalance even if already done today")
    paper.add_argument("--dry-run", action="store_true", help="show targets and trades without saving")
    paper.add_argument("--no-update", action="store_true", help="use cached bars only")

    risk = sub.add_parser("risk", help="next-day volatility, vol-target weight, stop distance, and size")
    risk.add_argument("--symbol", default="BTC/USDT")
    risk.add_argument("--source", default="auto")
    risk.add_argument("--model", default="har", help="naive, roll30, ewma, garch, har, shar, combo")
    risk.add_argument("--target-vol", type=float, default=None, dest="target_vol",
                      help="annualized, e.g. 0.4. Default: median of the symbol's past daily RV")
    risk.add_argument("--stop-sd", type=float, default=2.0, dest="stop_sd", help="stop distance in next-day SDs")
    risk.add_argument("--cap", type=float, default=1.0, help="largest weight; 1.0 means no leverage")
    risk.add_argument("--equity", type=float, default=None, help="account size, for a position size")
    risk.add_argument("--risk-pct", type=float, default=None, dest="risk_pct",
                      help="percent of equity lost if the stop is hit, e.g. 1")
    risk.add_argument("--json-out", default=None)
    risk.add_argument("--print-json", action="store_true")
    return parser


def _split_models(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def _format_price(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 100:
        return f"{value:.2f}"
    if magnitude >= 1:
        return f"{value:.4f}"
    return f"{value:.6f}"


def _print_predict(payload: dict) -> None:
    summary = payload["summary"]
    confidence = summary["confidence"]
    confidence_text = "n/a (single sample, no spread)" if confidence is None else f"{confidence:.3f}"
    print(f"Symbol:          {payload['symbol']}")
    print(f"Market:          {payload['market']}")
    print(f"Source:          {payload['source']}")
    print(f"Timeframe:       {payload['timeframe']}")
    print(f"As of:           {payload['as_of']}")
    print(f"Last close:      {_format_price(payload['last_close'])}")
    print(f"Model:           {payload['model']}")
    print(f"Device:          {payload['device']}")
    print(f"Lookback:        {payload['inputs']['lookback']} (max context {payload['inputs']['max_context']})")
    print(f"Pred length:     {payload['inputs']['pred_len']}")
    print(f"Samples:         {payload['inputs']['sample_count']}")
    print()
    print(f"Direction:       {summary['direction']}")
    print(f"Expected move:   {summary['expected_pct_change']:+.3f}%")
    print(
        f"Confidence:      {confidence_text}  "
        f"(agreement {summary['sample_agreement']:.2f}, "
        f"band width {summary['relative_band_width'] * 100:.2f}% of price)"
    )
    print(
        "Horizon close:   "
        f"median {_format_price(summary['horizon_close_median'])}  "
        f"[{_format_price(summary['horizon_close_lower'])}, "
        f"{_format_price(summary['horizon_close_upper'])}]"
    )
    print()
    print("Forecast closes, median [lower, upper]:")
    rows = payload["forecast"]
    show = rows if len(rows) <= 8 else rows[:2] + [None] + rows[-2:]
    for row in show:
        if row is None:
            print("  ...")
            continue
        print(
            f"  {row['timestamp']}  {_format_price(row['close'])}  "
            f"[{_format_price(row['close_lower'])}, {_format_price(row['close_upper'])}]"
        )
    print()
    print(f"Elapsed:         {payload['elapsed_seconds']:.1f}s")
    if payload.get("chart_path"):
        print(f"Chart:           {payload['chart_path']}")
    if payload.get("json_path"):
        print(f"JSON:            {payload['json_path']}")
    print()
    print(DISCLAIMER)
    print(DISCLAIMER_ZH)


def _print_backtest(payload: dict) -> None:
    metrics = payload["metrics"]
    accuracy = metrics["horizon_direction_accuracy"] * 100.0
    print(f"Symbol:          {payload['symbol']}")
    print(f"Source:          {payload['source']}")
    print(f"Timeframe:       {payload['timeframe']}")
    print(f"Model:           {payload['model']}")
    print(f"Device:          {payload['device']}")
    print(
        "Windows:         "
        f"{metrics['n_windows']}  lookback {payload['inputs']['lookback']}  "
        f"pred_len {payload['inputs']['pred_len']}  stride {payload['inputs']['stride']}  "
        f"samples {payload['inputs']['sample_count']}"
    )
    print(
        "Direction acc.:  "
        f"{accuracy:.1f}% ({metrics['horizon_direction_correct']}/{metrics['n_windows']}) "
        "at the horizon. 50% is a coin flip."
    )
    print(
        "Path MAE:        "
        f"model {_format_price(metrics['path_mae'])}   "
        f"persistence {_format_price(metrics['persistence_path_mae'])}   "
        f"skill {_fmt_skill(metrics['path_mae_skill'])}"
    )
    print(
        "Path MAPE:       "
        f"model {metrics['path_mape_pct']:.3f}%   "
        f"persistence {metrics['persistence_path_mape_pct']:.3f}%"
    )
    print(
        "Horizon MAE:     "
        f"model {_format_price(metrics['horizon_mae'])}   "
        f"persistence {_format_price(metrics['persistence_horizon_mae'])}   "
        f"skill {_fmt_skill(metrics['horizon_mae_skill'])}"
    )
    print(
        "Horizon MAPE:    "
        f"model {metrics['horizon_mape_pct']:.3f}%   "
        f"persistence {metrics['persistence_horizon_mape_pct']:.3f}%"
    )
    print()
    print("Per window (pred direction vs actual, horizon close):")
    for window in payload["windows"]:
        mark = "hit" if window["direction_correct"] else "miss"
        print(
            f"  {window['context_end']}  {mark:4}  "
            f"pred {window['pred_direction']:4} {_format_price(window['horizon_pred'])}  "
            f"actual {window['actual_direction']:4} {_format_price(window['horizon_actual'])}"
        )
    print()
    print(f"Elapsed:         {payload['elapsed_seconds']:.1f}s")
    if payload.get("json_path"):
        print(f"JSON:            {payload['json_path']}")
    print()
    print("Skill = 1 - model_MAE / persistence_MAE. Positive means closer than a flat last close.")
    print("A handful of windows is a smoke check, not evidence of an edge.")
    print(DISCLAIMER)
    print(DISCLAIMER_ZH)


def _fmt_skill(value) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.3f}"


def _print_compare(payload: dict) -> None:
    print(f"Device: {payload['device']}")
    print(f"Loaded: {', '.join(payload['loaded_models']) or '(none)'}")
    if payload["skipped_models"]:
        print("Skipped:")
        for item in payload["skipped_models"]:
            print(f"  {item['name']}: {item['reason']}")
    if payload["failures"]:
        print("Failures:")
        for item in payload["failures"]:
            print(f"  {item['name']} {item['symbol']} {item['timeframe']}: {item['reason']}")
    print(
        f"Direction tests flagged vs 50% (uncorrected, n>=30): "
        f"{payload['n_distinguishable_from_50pct_uncorrected']} / {payload['n_direction_tests']}"
    )
    if payload["any_positive_horizon_skill"]:
        print("Positive horizon skill vs flat:")
        for line in payload["any_positive_horizon_skill"]:
            print(f"  {line}")
    else:
        print("No model or ensemble had positive horizon MAE skill versus a flat close.")
    for series in payload["series"]:
        print(
            f"\n{series['symbol']} {series['timeframe']}  "
            f"test {series['n_test']}  val {series['n_val']}  "
            f"{series['test_start']} -> {series['test_end']}"
        )
        rows = list(series["models"].items())
        rows += [(f"ensemble:{name}", metrics) for name, metrics in series["ensemble"].items()]
        print(f"  {'name':22} {'dir':>6} {'skill':>8} {'net':>8} {'gross':>8} {'p50':>8}")
        for name, metrics in rows:
            skill = metrics.get("horizon_mae_skill")
            skill_text = "n/a" if skill is None else f"{skill:+.3f}"
            p_value = metrics.get("binomial_p_value")
            p_text = "n/a" if p_value is None else f"{p_value:.3f}"
            print(
                f"  {name:22} {metrics['horizon_direction_accuracy']:6.1%} "
                f"{skill_text:>8} {metrics['cumulative_return_net']:+8.1%} "
                f"{metrics['cumulative_return_gross']:+8.1%} {p_text:>8}"
            )
    print()
    print("Skill = 1 - model_horizon_MAE / flat_horizon_MAE. Positive means closer than predicting no change.")
    print("p50 is the two-sided binomial p-value against 50% direction accuracy. It is not multiple-test corrected.")
    print(DISCLAIMER)
    print(DISCLAIMER_ZH)


def cmd_compare(args) -> int:
    from kronos_analysis.forecasting.runner import compare_markets
    from kronos_analysis.plotting import plot_comparison_heatmaps

    args.models = _split_models(args.models)
    payload = compare_markets(args)
    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    chart_path = plot_comparison_heatmaps(payload, args.chart_out)
    payload_note = f"JSON: {json_path}\nChart: {chart_path}"
    _print_compare(payload)
    print(payload_note)
    return 0


def cmd_predict(args) -> int:
    if getattr(args, "models", None):
        return cmd_predict_models(args)
    if args.temperature <= 0:
        raise ValueError("temperature must be > 0")
    if args.lower_q >= args.upper_q:
        raise ValueError("lower-q must be below upper-q")
    if args.top_k < 0:
        raise ValueError("top-k must be >= 0")
    lookback, note = clamp_lookback(args.lookback, MODELS[args.model]["max_context"])
    if note:
        print(note, file=sys.stderr)
    print(f"Fetching {args.symbol} {args.timeframe} ({lookback} closed bars)...", flush=True)
    fetched = fetch_ohlcv(
        args.symbol,
        args.timeframe,
        limit=lookback,
        market=args.market,
        source=args.source,
    )
    history = fetched.frame.tail(lookback).reset_index(drop=True)
    device = resolve_device(args.device)
    print(f"Source: {fetched.source}. Loading {MODELS[args.model]['model_id']} on {device}...", flush=True)
    if args.seed is not None:
        set_seed(args.seed)
    predictor, spec = load_predictor(args.model, device)
    chart_path, json_path = default_forecast_paths(fetched.symbol, fetched.timeframe)
    if args.chart_out:
        chart_path = args.chart_out
    if args.json_out:
        json_path = args.json_out
    payload = run_forecast(
        history=history,
        predictor=predictor,
        spec=spec,
        symbol=fetched.symbol,
        timeframe=fetched.timeframe,
        market=fetched.market,
        source=fetched.source,
        device=device,
        pred_len=args.pred_len,
        sample_count=args.samples,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        lower_q=args.lower_q,
        upper_q=args.upper_q,
        seed=args.seed,
        chart_path=None if args.no_chart else Path(chart_path),
        json_path=None if args.no_json else Path(json_path),
    )
    payload["chart_path"] = None if args.no_chart else str(chart_path)
    payload["json_path"] = None if args.no_json else str(json_path)
    _print_predict(payload)
    if args.print_json:
        public = {key: value for key, value in payload.items() if not key.startswith("_")}
        print(json.dumps(public, indent=2, ensure_ascii=False))
    return 0


def cmd_predict_models(args) -> int:
    from kronos_analysis.forecasting.runner import forecast_live
    from kronos_analysis.plotting import plot_model_paths

    if args.temperature <= 0:
        raise ValueError("temperature must be > 0")
    args.models = _split_models(args.models)
    lookback, note = clamp_lookback(args.lookback, 512)
    if note:
        print(note, file=sys.stderr)
    args.lookback = lookback
    result = forecast_live(args)
    history = result.pop("history")
    result.pop("timestamps")
    paths = result.pop("paths")
    chart_path, json_path = default_forecast_paths(result["symbol"], result["timeframe"])
    if args.chart_out:
        chart_path = Path(args.chart_out)
    if args.json_out:
        json_path = Path(args.json_out)
    if not args.no_json:
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        Path(json_path).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not args.no_chart:
        plot_model_paths(
            history,
            paths,
            None,
            chart_path,
            title=f"{result['symbol']} {result['timeframe']} multi-model forecast",
        )
    summary = result["ensemble"]["median"]
    print(f"Symbol:          {result['symbol']}")
    print(f"Source:          {result['source']}")
    print(f"As of:           {result['as_of']}")
    print(f"Last close:      {result['last_close']}")
    print(f"Models:          {', '.join(result['models'])}")
    if result["skipped_models"]:
        for item in result["skipped_models"]:
            print(f"Skipped:         {item['name']}: {item['reason']}")
    print(f"Median ensemble: {summary['direction']}  {summary['expected_pct_change']:+.3f}%")
    print(f"Vote:            {result['ensemble']['vote']['direction']}  {result['ensemble']['vote']['votes']}")
    weights = result["ensemble"]["weighted"].get("weights")
    if weights:
        print("Weights:         " + ", ".join(f"{name}={weight:.2f}" for name, weight in weights.items()))
    print(f"JSON:            {json_path}")
    print(f"Chart:           {chart_path}")
    print(DISCLAIMER)
    print(DISCLAIMER_ZH)
    if args.print_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def cmd_backtest(args) -> int:
    if args.temperature <= 0:
        raise ValueError("temperature must be > 0")
    if args.top_k < 0:
        raise ValueError("top-k must be >= 0")
    stride = args.pred_len if args.stride is None else args.stride
    lookback, note = clamp_lookback(args.lookback, MODELS[args.model]["max_context"])
    if note:
        print(note, file=sys.stderr)
    needed = lookback + (args.windows - 1) * stride + args.pred_len
    print(
        f"Fetching {args.symbol} {args.timeframe} ({needed} closed bars for {args.windows} windows)...",
        flush=True,
    )
    fetched = fetch_ohlcv(
        args.symbol,
        args.timeframe,
        limit=needed,
        market=args.market,
        source=args.source,
    )
    history = fetched.frame.tail(needed).reset_index(drop=True)
    device = resolve_device(args.device)
    print(f"Source: {fetched.source}. Loading {MODELS[args.model]['model_id']} on {device}...", flush=True)
    if args.seed is not None:
        set_seed(args.seed)
    predictor, spec = load_predictor(args.model, device)
    json_path = Path(args.json_out) if args.json_out else default_backtest_path(fetched.symbol, fetched.timeframe)
    payload = run_backtest(
        history=history,
        predictor=predictor,
        spec=spec,
        symbol=fetched.symbol,
        timeframe=fetched.timeframe,
        market=fetched.market,
        source=fetched.source,
        device=device,
        lookback=lookback,
        pred_len=args.pred_len,
        n_windows=args.windows,
        stride=stride,
        sample_count=args.samples,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        json_path=None if args.no_json else json_path,
        verbose=args.verbose_sampling,
    )
    payload["json_path"] = None if args.no_json else str(json_path)
    _print_backtest(payload)
    if args.print_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def cmd_stack(args: argparse.Namespace) -> int:
    from kronos_analysis.plotting import plot_stack_report
    from kronos_analysis.stack.study import run_stack_study

    payload = run_stack_study(Path(args.cache_dir))
    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    chart = plot_stack_report(payload, args.chart_out)
    print(f"Wrote {json_path}")
    print(f"Wrote {chart}")
    _print_stack(payload)
    return 0


def cmd_xstack(args: argparse.Namespace) -> int:
    from kronos_analysis.plotting import plot_x_ablation
    from kronos_analysis.stack.external import run_x_study

    payload = run_x_study(Path(args.cache_dir))
    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    chart = plot_x_ablation(payload, args.chart_out)
    print(f"Wrote {json_path}")
    print(f"Wrote {chart}")
    _print_xstack(payload)
    return 0


def _print_xstack(payload: dict) -> None:
    print("Test skill vs flat on the X-covered windows.")
    for item in payload["series"]:
        cells = [
            ("timestral", item["references"]["timestral-28m"]["test"]["scores"]["horizon_mae_skill"]),
            ("mean", item["references"]["simple_mean"]["test"]["scores"]["horizon_mae_skill"]),
            ("price", item["stacks"]["price"]["test"]["scores"]["horizon_mae_skill"]),
            ("x", item["stacks"]["x"]["test"]["scores"]["horizon_mae_skill"]),
            ("x+news", item["stacks"]["x_news"]["test"]["scores"]["horizon_mae_skill"]),
        ]
        rendered = " ".join(
            f"{name}={value:+.3f}" if value is not None else f"{name}=n/a" for name, value in cells
        )
        split = item["split"]
        print(
            f"  {item['symbol']} {item['timeframe']} n={item['n_x_covered']} "
            f"test={split['n_test']}: {rendered}"
        )


def cmd_timestral_upgrades(args: argparse.Namespace) -> int:
    from kronos_analysis.plotting import plot_timestral_upgrades
    from kronos_analysis.timestral_upgrades import run_timestral_upgrades

    payload = run_timestral_upgrades(Path(args.cache_dir))
    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    chart = plot_timestral_upgrades(payload, args.chart_out)
    print(f"Wrote {json_path}")
    print(f"Wrote {chart}")
    _print_timestral(payload)
    return 0


def _print_timestral(payload: dict) -> None:
    adopted = payload["adoption"]["adopted"]
    print(f"Adopted: {adopted or 'none'}")
    names = list(payload["series"][0]["variants"])
    print("Mean test skill / mean hold-out skill")
    for name in names:
        test = []
        hold = []
        for item in payload["series"]:
            test.append(item["variants"][name]["test"]["scores"]["horizon_mae_skill"] or 0.0)
            hold.append(item["variants"][name]["holdout"]["scores"]["horizon_mae_skill"] or 0.0)
        print(f"  {name}: {sum(test)/len(test):+.3f} / {sum(hold)/len(hold):+.3f}")


def cmd_signal(args: argparse.Namespace) -> int:
    if getattr(args, "forecaster", "stack") == "timestral":
        from kronos_analysis.timestral_upgrades import live_timestral_signal

        study = None
        study_path = Path(args.study)
        if study_path.exists():
            study = json.loads(study_path.read_text(encoding="utf-8"))
        if args.variant != "adopted" and study is not None:
            study = json.loads(json.dumps(study))
            study.setdefault("adoption", {})["adopted"] = None if args.variant == "baseline" else args.variant
        payload = live_timestral_signal(args.symbol, args.timeframe, study, cache_dir=Path(args.cache_dir))
        text = json.dumps(payload, indent=2, ensure_ascii=False)
        if args.json_out:
            path = Path(args.json_out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        print(text)
        return 0
    from kronos_analysis.stack.study import live_signal

    payload = live_signal(args.symbol, args.timeframe, Path(args.cache_dir), device=args.device)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(text)
    return 0


def _print_stack(payload: dict) -> None:
    print("Test skill vs flat. Positive means closer than a flat close.")
    for item in payload["series"]:
        cells = [
            ("timestral", item["references"]["timestral-28m"]["test"]["scores"]["horizon_mae_skill"]),
            ("mean", item["references"]["simple_mean"]["test"]["scores"]["horizon_mae_skill"]),
            ("price", item["stacks"]["price"]["test"]["scores"]["horizon_mae_skill"]),
            ("news", item["stacks"]["news"]["test"]["scores"]["horizon_mae_skill"]),
        ]
        rendered = " ".join(f"{name}={value:+.3f}" if value is not None else f"{name}=n/a" for name, value in cells)
        print(f"  {item['symbol']} {item['timeframe']}: {rendered}")


def cmd_vol_study(args: argparse.Namespace) -> int:
    from kronos_analysis.vol.plot import plot_vol_study
    from kronos_analysis.vol.study import run_study

    symbols = [item.strip() for item in args.symbols.split(",") if item.strip()]
    payload, series = run_study(symbols, refresh=args.refresh)
    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    chart = plot_vol_study(payload, series, args.chart_out)
    print(f"Wrote {json_path}")
    print(f"Wrote {chart}")
    _print_vol_study(payload)
    return 0


def _print_vol_study(payload: dict) -> None:
    for symbol, result in payload["results"].items():
        chosen = result["chosen_model"]
        test = result["forecast_scores"]["h1"]["test"]["models"]
        dm = test[chosen]["dm_qlike_vs_roll30"] or {}
        p_value = dm.get("p")
        p_text = f"{p_value:.2g}" if p_value is not None else "n/a"
        print(f"{symbol} test {result['test_days'][0]} .. {result['test_days'][1]}, vol model {chosen}")
        print(f"  next-day QLIKE vs roll30: {test[chosen]['qlike_skill_vs_roll30']:+.1%} (DM p={p_text})")
        for name, body in result["strategies"].items():
            perf = body["performance"]
            diff = body.get("sharpe_vs_buy_hold")
            tail = f"  vs hold {diff['diff']:+.2f}, p={diff['p_one_sided']:.2f}" if diff else ""
            print(
                f"  {name:17s} CAGR {perf['cagr']:+.1%}  Sharpe {perf['sharpe']:+.2f}  "
                f"max DD {perf['max_drawdown']:.0%}  worst day {perf['worst_day']:.1%}{tail}"
            )


def cmd_portfolio_study(args: argparse.Namespace) -> int:
    from kronos_analysis.vol.plot import plot_portfolio
    from kronos_analysis.vol.portfolio import run_portfolio

    payload, series = run_portfolio(refresh=args.refresh)
    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    chart = plot_portfolio(payload, series, args.chart_out)
    print(f"Wrote {json_path}")
    print(f"Wrote {chart}")
    for name, body in payload["strategies"].items():
        perf = body["performance"]
        print(
            f"  {name:12s} CAGR {perf['cagr']:+.1%}  Sharpe {perf['sharpe']:+.2f}  "
            f"max DD {perf['max_drawdown']:.0%}  worst day {perf['worst_day']:.1%}"
        )
    pooled = payload["pooled_single_coin"]
    print(
        f"  Each coin alone, trend minus hold Sharpe: mean {pooled['mean_sharpe_diff']:+.2f} "
        f"(p={pooled['p_one_sided']:.2f}), better on {pooled['coins_better']}/{pooled['coins']}"
    )
    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    from kronos_analysis.vol.optimize import run_walk_forward
    from kronos_analysis.vol.plot import plot_walk_forward

    payload, series = run_walk_forward()
    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    chart = plot_walk_forward(payload, series, args.chart_out)
    print(f"Wrote {json_path}")
    print(f"Wrote {chart}")
    for name in ("ew_hold", "default", "walk_forward", "hindsight_best"):
        perf = payload[name]["performance"]
        label = payload[name].get("config", "")
        print(
            f"  {name:14s} Sharpe {perf['sharpe']:+.2f}  CAGR {perf['cagr']:+.1%}  "
            f"max DD {perf['max_drawdown']:.0%}  {label}"
        )
    print(f"  Live configuration: {payload['live_config']['config']}")
    return 0


def cmd_paper(args: argparse.Namespace) -> int:
    from kronos_analysis.vol.paper import config_from_study, run_paper

    config = config_from_study(Path(args.study))
    summary = run_paper(
        Path(args.state_dir),
        capital=args.capital,
        config=config,
        update=not args.no_update,
        force=args.force,
        dry_run=args.dry_run,
    )
    price = _format_price
    print(f"Paper book  {summary['time']}  signals as of end of {summary['as_of_day']} UTC")
    print(f"  Rule:      {summary['config']}")
    print(
        f"  Equity:    {price(summary['equity'])}  ({summary['return_since_start']:+.2%} since start), "
        f"invested {summary['invested']:.0%}"
    )
    if summary["targets"]:
        print("  Targets:   " + ", ".join(f"{c} {w:.0%}" for c, w in summary["targets"].items()))
    else:
        print("  Targets:   all cash (no coin passes the trend rule)")
    for coin, body in summary["positions"].items():
        print(f"  Holding:   {coin} {body['units']:.6g} units, {price(body['value'])} ({body['weight']:.0%})")
    if summary["trades"]:
        for trade in summary["trades"]:
            print(
                f"  Trade:     {trade['side']} {trade['coin']} {trade['units']:.6g} @ {price(trade['price'])} "
                f"(fee {trade['fee']:.2f})"
            )
    elif summary["rebalanced"]:
        print("  Trades:    none needed")
    else:
        print("  Trades:    already rebalanced today; marked to market only")
    if summary["delisted_or_stale"]:
        print("  Skipped (no recent data): " + ", ".join(summary["delisted_or_stale"]))
    print("  " + ("Dry run, nothing saved." if args.dry_run else f"Saved to {args.state_dir}"))
    print("  Paper trading only. Not investment advice.")
    return 0


def cmd_risk(args: argparse.Namespace) -> int:
    from kronos_analysis.data import fetch_ohlcv
    from kronos_analysis.vol.risk import LIVE_HOURS, risk_readout

    if (args.equity is None) != (args.risk_pct is None):
        raise ValueError("--equity and --risk-pct go together")
    fetched = fetch_ohlcv(args.symbol, "1h", LIVE_HOURS, source=args.source)
    payload = risk_readout(
        fetched.frame,
        args.symbol,
        fetched.source,
        model=args.model,
        target_vol=args.target_vol,
        stop_sd=args.stop_sd,
        cap=args.cap,
        equity=args.equity,
        risk_pct=args.risk_pct,
    )
    _print_risk(payload)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"Wrote {path}")
    if args.print_json:
        print(text)
    return 0


def _print_risk(payload: dict) -> None:
    price = _format_price
    stop = payload["stop"]
    print(f"{payload['symbol']}  as of end of {payload['as_of_day']} UTC  ({payload['source']})")
    print(f"  Last close:        {price(payload['last_close'])}")
    print(
        f"  Next-day vol:      {payload['next_day_vol_pct']:.2f}%  "
        f"({payload['next_day_ann_vol']:.0%} annualized, {payload['model']})"
    )
    print(f"  Next 7 days:       {payload['next_7d_ann_vol']:.0%} annualized")
    print(f"  Regime:            {payload['regime']} ({payload['vol_percentile_vs_history']:.0f}th percentile)")
    low, high = payload["range_80"]
    print(f"  80% range:         {price(low)} - {price(high)}")
    print(f"  Vol-target weight: {payload['vol_target_weight']:.2f}  (target {payload['target_ann_vol']:.0%}, cap {payload['cap']:g})")
    trend = payload["trend"]
    votes = ", ".join(f"{days}d {'up' if up else 'down'}" for days, up in trend["votes"].items())
    print(f"  Trend score:       {trend['score']:.2f}  ({votes})")
    print(f"  Trend x vol:       {payload['trend_vol_weight']:.2f}  <- suggested long weight")
    print(
        f"  Stop ({stop['sd_multiple']:g} SD):       {stop['distance_pct']:.2f}%  "
        f"long {price(stop['long_stop'])} / short {price(stop['short_stop'])}"
    )
    size = payload.get("size")
    if size:
        print(
            f"  Size:              {size['units']:.6g} units, notional {price(size['notional'])}, "
            f"loss at stop {price(size['loss_at_stop'])} (limited by {size['binding']})"
        )
    print("  Trend score is a filter whose backtest edge is not statistically significant. Not investment advice.")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "predict":
            return cmd_predict(args)
        if args.command == "backtest":
            return cmd_backtest(args)
        if args.command == "compare":
            return cmd_compare(args)
        if args.command == "stack":
            return cmd_stack(args)
        if args.command == "signal":
            return cmd_signal(args)
        if args.command == "xstack":
            return cmd_xstack(args)
        if args.command == "timestral-upgrades":
            return cmd_timestral_upgrades(args)
        if args.command == "vol-study":
            return cmd_vol_study(args)
        if args.command == "portfolio-study":
            return cmd_portfolio_study(args)
        if args.command == "optimize":
            return cmd_optimize(args)
        if args.command == "paper":
            return cmd_paper(args)
        if args.command == "risk":
            return cmd_risk(args)
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.error(f"unknown command {args.command}")
    return 2
