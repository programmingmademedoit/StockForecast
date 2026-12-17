import argparse
import json
import hashlib
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from stock_data import ROOT, DATA_DIR, read_prices, ticker_symbol

ORDER = (1, 1, 0)
TEST_SIZE = 5
GAP_DAYS = 14
BENCHMARK_LAG = 20
WINDOW_OFFSETS = (189, 126, 63, 0)
MIN_TRAIN_SIZE = 100
PLOT_HISTORY_SIZE = 30
MODELS = ("naive", "arima", "arimax")


def prepare_data(ticker: str, benchmark: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    target = read_prices(ticker) if data_dir == DATA_DIR else read_prices(ticker, data_dir)
    market = (read_prices(benchmark) if data_dir == DATA_DIR else read_prices(benchmark, data_dir)).rename(columns={"close": "benchmark_close"})
    if "/" in ticker:
        expected = pd.date_range(target.date.iloc[0], target.date.iloc[-1])
        if list(target.date) != list(expected) or list(target.date) != list(market.date):
            raise ValueError("Crypto requires matching complete daily target/benchmark calendars.")
    data = target.merge(market, on="date", how="left", validate="one_to_one")
    if data["benchmark_close"].isna().any():
        missing = data.loc[data["benchmark_close"].isna(), "date"].iloc[0]
        raise ValueError(f"{benchmark} is missing a close on {missing:%Y-%m-%d}. Use matching date ranges and market calendars.")
    data["benchmark_lagged"] = data["benchmark_close"].shift(BENCHMARK_LAG)
    data["benchmark_source_date"] = data["date"].shift(BENCHMARK_LAG)
    return data.iloc[BENCHMARK_LAG:].reset_index(drop=True)


def evaluate_window(data: pd.DataFrame, offset: int, include_gap: bool = False) -> pd.DataFrame:
    test_end = len(data) - offset
    test_start = test_end - TEST_SIZE
    if test_start < MIN_TRAIN_SIZE:
        raise ValueError("Insufficient history for the selected windows. Download a longer date range.")

    requested_cutoff = data["date"].iloc[test_start] - pd.Timedelta(days=GAP_DAYS)
    train = data.loc[data["date"] <= requested_cutoff]
    if len(train) < MIN_TRAIN_SIZE:
        raise ValueError(f"Need at least {MIN_TRAIN_SIZE} training rows by {requested_cutoff:%Y-%m-%d}.")

    cutoff = train["date"].iloc[-1]
    gap_size = test_start - len(train)
    steps = gap_size + TEST_SIZE
    future = data.iloc[len(train):test_end]
    if (future["benchmark_source_date"] > cutoff).any():
        raise ValueError("Increase BENCHMARK_LAG so all predictor values are known at the cutoff.")

    train_closes = train["close"]
    fitted_arima = ARIMA(train_closes, order=ORDER).fit(method_kwargs={"maxiter": 200})
    fitted_arimax = ARIMA(train_closes, exog=train[["benchmark_lagged"]], order=ORDER).fit(method_kwargs={"maxiter": 200})
    if not all(model.mle_retvals.get("converged", False) for model in (fitted_arima, fitted_arimax)):
        raise ValueError(f"A model did not converge for cutoff {cutoff:%Y-%m-%d}.")

    forecast_start = 0 if include_gap else gap_size
    results = future.iloc[forecast_start:][["date", "close", "benchmark_source_date"]].copy()
    results["requested_cutoff"] = requested_cutoff
    results["cutoff"] = cutoff
    results["gap_sessions"] = gap_size
    results["forecast_step"] = range(forecast_start + 1, steps + 1)
    results["naive"] = train_closes.iloc[-1]
    results["arima"] = fitted_arima.forecast(steps=steps).to_numpy()[forecast_start:]
    results["arimax"] = fitted_arimax.forecast(
        steps=steps, exog=future[["benchmark_lagged"]]
    ).to_numpy()[forecast_start:]
    return results


def score_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    scores = []
    groups = list(predictions.groupby("cutoff", sort=True)) + [("all", predictions)]
    for cutoff, rows in groups:
        for model in MODELS:
            errors = rows[model] - rows["close"]
            scores.append({
                "cutoff": cutoff if cutoff == "all" else cutoff.strftime("%Y-%m-%d"),
                "model": model,
                "sessions": len(rows),
                "mae": errors.abs().mean(),
                "rmse": np.sqrt(errors.pow(2).mean()),
            })
    return pd.DataFrame(scores)


def save_plot(predictions: pd.DataFrame, ticker: str, path) -> None:
    windows = list(predictions.groupby("cutoff", sort=True))
    fig, axes = plt.subplots(len(windows), 1, figsize=(9, 3 * len(windows)), squeeze=False)
    for axis, (cutoff, rows) in zip(axes[:, 0], windows):
        axis.plot(rows["date"], rows["close"], label="Actual", marker="o")
        for model in MODELS:
            axis.plot(rows["date"], rows[model], label=model.upper(), linestyle="--")
        axis.set(title=f"{ticker} | cutoff {cutoff:%Y-%m-%d}", ylabel="Close (USD)")
        axis.set_xticks(rows["date"], labels=rows["date"].dt.strftime("%Y-%m-%d"))
        axis.legend()
        axis.tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_context_plot(data: pd.DataFrame, forecasts: pd.DataFrame, ticker: str, path) -> None:
    """Show known history and the full forecast; score only the five test sessions."""
    windows = list(forecasts.groupby("cutoff", sort=True))
    fig, axes = plt.subplots(len(windows), 1, figsize=(12, 4 * len(windows)), squeeze=False)
    for axis, (cutoff, rows) in zip(axes[:, 0], windows):
        history = data.loc[data["date"] <= cutoff].tail(PLOT_HISTORY_SIZE)
        scored = rows.loc[rows["forecast_step"] > rows["gap_sessions"]]
        actual = pd.concat([history.tail(1), rows], ignore_index=True)
        axis.plot(history["date"], history["close"], color="slategray", label=f"Known history (last {PLOT_HISTORY_SIZE} sessions)")
        axis.plot(actual["date"], actual["close"], color="tab:blue", marker="o", markersize=3, label="Actual after cutoff")
        for model, color in zip(MODELS, ("tab:orange", "tab:green", "tab:red")):
            axis.plot(rows["date"], rows[model], label=model.upper(), color=color, linestyle="--")
        axis.axvline(cutoff, color="black", linestyle=":", label="Forecast cutoff")
        axis.axvspan(cutoff, scored["date"].iloc[0], color="gray", alpha=0.1, label="Gap (not scored)")
        axis.axvspan(scored["date"].iloc[0], scored["date"].iloc[-1], color="green", alpha=0.1, label="Five scored sessions")
        errors = [f"{model.upper()} {(scored[model] - scored['close']).abs().mean():.2f}" for model in MODELS]
        axis.set(title=f"{ticker} | forecast cutoff {cutoff:%Y-%m-%d}\nScored MAE (USD): " + " | ".join(errors), ylabel="Close (USD)")
        ticks = pd.DatetimeIndex([history["date"].iloc[0], cutoff, scored["date"].iloc[0], scored["date"].iloc[-1]])
        axis.set_xticks(ticks, labels=ticks.strftime("%Y-%m-%d"))
        axis.tick_params(axis="x", labelrotation=15)
        axis.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", type=ticker_symbol, default="NVDA")
    parser.add_argument("--benchmark", type=ticker_symbol, help="Default: QQQ for stocks, BTC/USD for crypto (ETH/USD for BTC/USD).")
    parser.add_argument("--output", type=Path, help="Save a rerun in a separate directory.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--download", action="store_true", help="Download a separate snapshot before analysis.")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2025-12-31")
    args = parser.parse_args()
    if args.benchmark is None:
        args.benchmark = ("ETH/USD" if args.ticker == "BTC/USD" else "BTC/USD") if "/" in args.ticker else "QQQ"
    if "/" in args.ticker and (not args.ticker.endswith("/USD") or not args.benchmark.endswith("/USD")):
        parser.error("Use USD crypto pairs for both target and benchmark.")
    run_name = args.ticker.lower().replace("/", "_") + "_" + args.benchmark.lower().replace("/", "_") + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if args.ticker == args.benchmark:
        parser.error("Choose a benchmark different from the target ticker.")

    try:
        if args.download:
            from download_prices import download_pair
            args.data_dir = ROOT / "data" / "runs" / run_name
            download_pair(args.ticker, args.benchmark, args.start, args.end, args.data_dir)
        data = prepare_data(args.ticker, args.benchmark, args.data_dir)
        forecasts = pd.concat(
            [evaluate_window(data, offset, include_gap=True) for offset in WINDOW_OFFSETS], ignore_index=True
        )
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))

    predictions = forecasts.loc[forecasts["forecast_step"] > forecasts["gap_sessions"]].reset_index(drop=True)
    scores = score_predictions(predictions)
    output = args.output or ROOT / "results" / "runs" / run_name
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "predictions.csv", index=False, date_format="%Y-%m-%d")
    scores.to_csv(output / "metrics.csv", index=False)
    save_plot(predictions, args.ticker, output / "forecasts.png")
    forecasts.to_csv(output / "full_forecasts.csv", index=False, date_format="%Y-%m-%d")
    save_context_plot(data, forecasts, args.ticker, output / "forecasts_context.png")
    from stock_data import price_path
    inputs = {}
    for symbol in (args.ticker, args.benchmark):
        path = price_path(symbol, args.data_dir)
        if not path.exists():
            path = args.data_dir / (symbol.lower().replace("/", "_") + ".csv")
        inputs[symbol] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    metadata = {"ticker": args.ticker, "benchmark": args.benchmark,
                "inputs": inputs, "downloaded_this_run": args.download,
                "source": "Twelve Data daily closes", "order": ORDER,
                "benchmark_lag": BENCHMARK_LAG, "gap_calendar_days": GAP_DAYS,
                "scored_sessions": TEST_SIZE, "window_offsets": WINDOW_OFFSETS,
                "cutoff_meaning": "After completion of the daily bar; crypto UTC, stocks exchange local time"}
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(scores.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(f"Saved predictions, metrics and plots to {output}")


if __name__ == "__main__":
    main()
