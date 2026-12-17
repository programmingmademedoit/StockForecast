import argparse
import hashlib
import importlib.metadata
import json
import platform
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA

from analyze_prices import BENCHMARK_LAG, GAP_DAYS, MIN_TRAIN_SIZE, TEST_SIZE, prepare_data
from stock_data import ROOT, read_prices

TICKERS = ("NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "JPM", "XOM")
ORDERS = ((1, 1, 0), (2, 1, 0), (0, 1, 1))
FEATURES = ("benchmark_lagged", "return_20", "return_15")
OUTPUT = ROOT / "results" / "monthly_rerun"
MAX_ITERATIONS = 200
DATE_COLUMNS = ["date", "requested_cutoff", "cutoff", "source_date"]


def load_data(ticker: str) -> pd.DataFrame:
    """Use identical training rows for every order and benchmark feature."""
    target, market = read_prices(ticker), read_prices("QQQ")
    if not target["date"].equals(market["date"]):
        raise ValueError("The monthly experiment requires identical target/QQQ dates.")
    features = market[["date"]].copy()
    returns = market["close"].pct_change(fill_method=None)
    for lag in (20, 15):
        features[f"return_{lag}"] = returns.shift(lag)
        features[f"return_{lag}_source"] = market["date"].shift(lag)
    data = prepare_data(ticker, "QQQ").merge(features, on="date", validate="one_to_one")
    # A lagged one-session return needs one extra initial close, so drop it
    # for ALL candidates, including the baseline and the original models.
    return data.dropna(subset=list(FEATURES)).reset_index(drop=True)


def monthly_windows(data: pd.DataFrame) -> pd.DataFrame:
    """Score the first five observed sessions of every eligible 2023–2025 month."""
    windows = []
    for month, rows in data.groupby(data["date"].dt.to_period("M"), sort=True):
        if month.year not in (2023, 2024, 2025):
            continue
        if len(rows) < TEST_SIZE:
            raise ValueError(f"Incomplete five-session window: {month}")
        start = int(rows.index[0])
        requested = data["date"].iloc[start] - pd.Timedelta(days=GAP_DAYS)
        train = data.loc[data["date"] <= requested]
        if len(train) < MIN_TRAIN_SIZE:
            raise ValueError(f"Insufficient training history for {month}")
        windows.append({
            "month": str(month), "split": "validation" if month.year < 2025 else "test",
            "test_start": start, "test_end": start + TEST_SIZE,
            "requested_cutoff": requested, "cutoff": train["date"].iloc[-1],
            "train_sessions": len(train), "gap_sessions": start - len(train),
            "first_scored_date": data["date"].iloc[start],
            "last_scored_date": data["date"].iloc[start + TEST_SIZE - 1],
        })
    windows = pd.DataFrame(windows)
    if len(windows) != 36:
        raise ValueError("Expected all 36 months from January 2023 through December 2025.")
    return windows


def candidate_id(order, feature: str | None) -> str:
    if order is None:
        return "naive"
    family = "arima" if feature is None else "arimax"
    suffix = "" if feature is None else f"_{feature}"
    return f"{family}_{''.join(map(str, order))}{suffix}"


def fit_window(data: pd.DataFrame, window, order, feature: str | None):
    """Fit only through the cutoff and forecast every gap/test step."""
    train = data.loc[data["date"] <= window.cutoff]
    future = data.iloc[len(train):int(window.test_end)]
    fitted = None
    source = pd.Series(pd.NaT, index=future.index, dtype="datetime64[ns]")
    if order is None:
        values = np.repeat(train["close"].iloc[-1], len(future))
    else:
        exog, future_exog = None, None
        if feature is not None:
            source_column = "benchmark_source_date" if feature == "benchmark_lagged" else f"{feature}_source"
            source = future[source_column]
            if source.isna().any() or (source > window.cutoff).any():
                raise ValueError("A forecast benchmark input was unavailable at the cutoff.")
            exog, future_exog = train[[feature]], future[[feature]]
        with warnings.catch_warnings(record=True):
            fitted = ARIMA(train["close"], exog=exog, order=order, trend="n").fit(
                method_kwargs={"maxiter": MAX_ITERATIONS}
            )
        if not fitted.mle_retvals.get("converged", False):
            raise ValueError(f"Model did not converge within {MAX_ITERATIONS} iterations.")
        values = fitted.forecast(steps=len(future), exog=future_exog).to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("Model produced nonfinite forecasts.")
    result = future[["date", "close"]].copy()
    result["prediction"] = values
    result["source_date"] = source
    result["forecast_step"] = range(1, len(future) + 1)
    result["scored"] = result["forecast_step"] > int(window.gap_sessions)
    return result, fitted


def validate_paths(paths, data, windows, feature):
    """Check a complete gap/test path against the input data and schedule."""
    expected = []
    for window in windows.itertuples(index=False):
        rows = data.iloc[int(window.train_sessions):int(window.test_end)][["date", "close"]].copy()
        rows["month"], rows["split"] = window.month, window.split
        rows["cutoff"], rows["requested_cutoff"] = window.cutoff, window.requested_cutoff
        rows["gap_sessions"], rows["train_sessions"] = window.gap_sessions, window.train_sessions
        rows["forecast_step"] = range(1, len(rows) + 1)
        rows["scored"] = rows["forecast_step"] > window.gap_sessions
        expected.append(rows)
    expected = pd.concat(expected, ignore_index=True)
    metadata = list(expected.columns.drop("close"))
    if not paths[metadata].reset_index(drop=True).equals(expected[metadata]):
        raise ValueError("Forecast path does not match the complete expected dates and window metadata.")
    if not np.allclose(paths["close"], expected["close"], rtol=0, atol=1e-10):
        raise ValueError("Forecast actual prices differ from the input snapshot.")
    failed = paths["prediction"].isna()
    has_error = paths["error"].astype("string").fillna("").ne("")
    if np.isinf(paths["prediction"]).any() or not failed.eq(has_error).all():
        raise ValueError("Forecasts must be finite, or missing with an explicit fit error.")
    if feature is not None:
        column = "benchmark_source_date" if feature == "benchmark_lagged" else f"{feature}_source"
        sources = paths["date"].map(data.set_index("date")[column])
        available = paths["source_date"].eq(sources) & paths["source_date"].le(paths["cutoff"])
        if not available.loc[~failed].all():
            raise ValueError("Forecast benchmark source dates do not match available inputs.")


def run_candidate(ticker, data, windows, order, feature, split, output=OUTPUT):
    """Cache complete paths; retain failed windows as explicit missing forecasts."""
    initialize(output)
    name = candidate_id(order, feature)
    selected = windows if split == "all" else windows.loc[windows["split"] == split]
    directory = output / ticker.lower() / "paths"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{split}_{name}.csv"
    if path.exists():
        result = pd.read_csv(path, parse_dates=DATE_COLUMNS)
        if not result["ticker"].eq(ticker).all() or not result["candidate"].eq(name).all():
            raise ValueError(f"Cached ticker/candidate does not match {path}.")
        validate_paths(result, data, selected, feature)
        return result
    all_path = directory / f"all_{name}.csv"
    if split != "all" and all_path.exists():
        existing = pd.read_csv(all_path, parse_dates=DATE_COLUMNS)
        if not existing["ticker"].eq(ticker).all() or not existing["candidate"].eq(name).all():
            raise ValueError(f"Cached ticker/candidate does not match {all_path}.")
        validate_paths(existing, data, windows, feature)
        result = existing.loc[existing["split"] == split].copy()
        result.to_csv(path, index=False, date_format="%Y-%m-%d")
        return result
    paths = []
    for window in selected.itertuples(index=False):
        error = ""
        try:
            rows, _ = fit_window(data, window, order, feature)
        except (ValueError, np.linalg.LinAlgError) as failure:
            # Never quietly remove a difficult window or score a partial fit.
            rows = data.iloc[int(window.train_sessions):int(window.test_end)][["date", "close"]].copy()
            rows["prediction"] = np.nan
            rows["source_date"] = pd.NaT
            rows["forecast_step"] = range(1, len(rows) + 1)
            rows["scored"] = rows["forecast_step"] > int(window.gap_sessions)
            error = str(failure)
        rows["ticker"], rows["candidate"] = ticker, name
        rows["month"], rows["split"] = window.month, window.split
        rows["requested_cutoff"], rows["cutoff"] = window.requested_cutoff, window.cutoff
        rows["gap_sessions"], rows["train_sessions"] = window.gap_sessions, window.train_sessions
        rows["error"] = error
        paths.append(rows)
    result = pd.concat(paths, ignore_index=True)
    validate_paths(result, data, selected, feature)
    result.to_csv(path, index=False, date_format="%Y-%m-%d")
    failures = result.loc[result["scored"] & result["prediction"].isna(), "month"].nunique()
    print(f"{ticker} {split} {name}: {len(selected)} windows, {failures} failed", flush=True)
    return result


def score_paths(paths: pd.DataFrame) -> pd.DataFrame:
    """A score is undefined if ANY requested forecast is missing."""
    scores = []
    for (ticker, candidate, split), rows in paths.loc[paths["scored"]].groupby(
        ["ticker", "candidate", "split"], sort=True
    ):
        years = range(2023, 2025) if split == "validation" else [2025]
        months = {f"{year}-{month:02}" for year in years for month in range(1, 13)}
        if (split not in ("validation", "test") or set(rows["month"]) != months
                or not rows.groupby("month").size().eq(TEST_SIZE).all()
                or rows.duplicated(["month", "date"]).any()):
            raise ValueError("Scoring requires every expected month and five unique scored dates per month.")
        if not np.isfinite(rows["close"]).all() or np.isinf(rows["prediction"]).any():
            raise ValueError("Scoring requires finite actual prices and no infinite predictions.")
        groups = list(rows.groupby("month", sort=True)) + [("all", rows)]
        for month, group in groups:
            complete = group["prediction"].notna().all()
            errors = group["prediction"] - group["close"]
            scores.append({
                "ticker": ticker, "candidate": candidate, "split": split, "month": month,
                "sessions": len(group), "failed_sessions": int(group["prediction"].isna().sum()),
                "mae": errors.abs().mean() if complete else np.nan,
                "rmse": np.sqrt(errors.pow(2).mean()) if complete else np.nan,
            })
    return pd.DataFrame(scores)


def relative_scores(scores: pd.DataFrame) -> pd.DataFrame:
    baseline = scores.loc[scores["candidate"] == "naive", ["ticker", "split", "month", "mae"]]
    baseline = baseline.rename(columns={"mae": "naive_mae"})
    result = scores.merge(baseline, on=["ticker", "split", "month"], how="left",
                          validate="many_to_one", indicator=True)
    if not result["_merge"].eq("both").all():
        raise ValueError("Every score needs a matching naive baseline.")
    result = result.drop(columns="_merge")
    denominator = result["naive_mae"].replace(0, np.nan)
    result["mae_improvement_pct"] = 100 * (1 - result["mae"] / denominator)
    return result


def choose_candidate(scores: pd.DataFrame) -> str:
    if not scores["split"].eq("validation").all():
        raise ValueError("Model selection accepts validation scores only.")
    overall = scores.loc[(scores["month"] == "all") & scores["mae"].notna()]
    if overall.empty:
        raise ValueError("No candidate completed every validation window.")
    # MAE is the declared objective; RMSE then identifier break exact ties.
    return overall.sort_values(["mae", "rmse", "candidate"]).iloc[0]["candidate"]


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def environment_info():
    return {
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name)
                     for name in ("numpy", "pandas", "matplotlib", "statsmodels", "scipy")},
        "sources_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                           for name in ("monthly_backtest.py", "analyze_prices.py", "stock_data.py")},
    }


def initialize(output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted((ROOT / "data").glob("*.csv"))}
    settings = {
        "tickers": TICKERS, "benchmark": "QQQ", "orders": ORDERS, "features": FEATURES,
        "validation_years": [2023, 2024], "test_year": 2025,
        "scored_sessions": TEST_SIZE, "gap_calendar_days": GAP_DAYS,
        "benchmark_lag_sessions": BENCHMARK_LAG, "minimum_training_sessions": MIN_TRAIN_SIZE,
        "fit_max_iterations": MAX_ITERATIONS, "trend": "n",
        "window_rule": "First five observed sessions of each calendar month",
        "selection_rule": "Complete validation coverage; minimum pooled MAE; RMSE/id break ties",
        "feature_rule": "Keep the stage-2 ARIMAX order fixed; choose feature using validation only",
        "common_warmup": "Drop 21 original sessions for all candidates",
        "initial_training_year": 2022,
        "test_caveat": "Some 2025 outcomes were inspected in the earlier experiment; not a wholly unseen research holdout.",
        "inputs_sha256": hashes,
    }
    # Round-trip converts tuples to JSON lists before equality checking.
    settings = json.loads(json.dumps(settings))
    protocol = output / "protocol.json"
    environment = output / "environment.json"
    current_environment = environment_info()
    if protocol.exists():
        if (read_json(protocol) != settings or not environment.exists()
                or read_json(environment) != current_environment):
            raise ValueError("Inputs, settings, code or environment changed (or legacy cache). Use --output with a new directory.")
    else:
        if any(output.iterdir()):
            raise ValueError("An experiment without a protocol must start in an empty output directory.")
        write_json(protocol, settings)
        write_json(environment, current_environment)
        preserved = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in (ROOT / "results").rglob("*")
                     if path.is_file() and not path.is_relative_to(output)}
        write_json(output / "preserved_results.json", preserved)


def stage_monthly(output=OUTPUT):
    paths, schedules = [], []
    for ticker in TICKERS:
        data = load_data(ticker)
        windows = monthly_windows(data)
        schedules.append(windows.assign(ticker=ticker))
        for order, feature in ((None, None), ((1, 1, 0), None), ((1, 1, 0), FEATURES[0])):
            paths.append(run_candidate(ticker, data, windows, order, feature, "all", output))
    pd.concat(schedules, ignore_index=True).to_csv(output / "monthly_windows.csv", index=False)
    scores = score_paths(pd.concat(paths, ignore_index=True))
    scores.to_csv(output / "fixed_monthly_metrics.csv", index=False)


def stage_select(output=OUTPUT):
    choices, all_scores = {}, []
    for ticker in TICKERS:
        data = load_data(ticker)
        windows = monthly_windows(data)
        choices[ticker] = {}
        for family, feature in (("arima", None), ("arimax", FEATURES[0])):
            paths = [run_candidate(ticker, data, windows, order, feature, "validation", output)
                     for order in ORDERS]
            scores = score_paths(pd.concat(paths, ignore_index=True))
            winner = choose_candidate(scores)
            order = next(order for order in ORDERS if candidate_id(order, feature) == winner)
            choices[ticker][family] = {"order": order, "candidate": winner}
            all_scores.append(scores)
        print(f"Selected orders for {ticker}: {choices[ticker]}", flush=True)
    pd.concat(all_scores, ignore_index=True).to_csv(output / "order_validation_metrics.csv", index=False)
    write_json(output / "selected_orders.json", choices)


def stage_compare(output=OUTPUT):
    scores = pd.read_csv(output / "order_validation_metrics.csv")
    fixed = pd.read_csv(output / "fixed_monthly_metrics.csv")
    baseline = fixed.loc[(fixed["candidate"] == "naive") & (fixed["split"] == "validation")]
    relative_scores(pd.concat([scores, baseline], ignore_index=True)).to_csv(
        output / "validation_baseline_comparison.csv", index=False
    )
    relative_scores(fixed).to_csv(output / "fixed_baseline_comparison.csv", index=False)


def stage_diagnostics(output=OUTPUT):
    choices = read_json(output / "selected_orders.json")
    summaries = []
    for ticker in TICKERS:
        data = load_data(ticker)
        windows = monthly_windows(data)
        window = next(windows.loc[windows["split"] == "validation"].tail(1).itertuples(index=False))
        fig, axes = plt.subplots(2, 3, figsize=(13, 6))
        residual_tables = []
        for index, (family, feature) in enumerate((("arima", None), ("arimax", FEATURES[0]))):
            order = tuple(choices[ticker][family]["order"])
            _, fitted = fit_window(data, window, order, feature)
            # Exclude state initialization for the diagnostic, not model fitting.
            burn = max(20, int(fitted.loglikelihood_burn))
            residuals = np.asarray(fitted.resid)[burn:]
            dates = data.loc[data["date"] <= window.cutoff, "date"].iloc[burn:]
            test = acorr_ljungbox(residuals, lags=[10, 20], model_df=order[0] + order[2], return_df=True)
            squared = acorr_ljungbox(residuals ** 2, lags=[10, 20], model_df=0, return_df=True)
            for lag in (10, 20):
                summaries.append({
                    "ticker": ticker, "family": family, "order": str(order), "cutoff": window.cutoff,
                    "residual_count": len(residuals), "initial_residuals_omitted": burn,
                    "residual_mean": float(residuals.mean()), "residual_std": float(residuals.std(ddof=1)),
                    "lag": lag, "lb_stat": test.loc[lag, "lb_stat"], "lb_pvalue": test.loc[lag, "lb_pvalue"],
                    "squared_lb_pvalue": squared.loc[lag, "lb_pvalue"],
                })
            residual_tables.append(pd.DataFrame({"date": dates.to_numpy(), "family": family, "residual": residuals}))
            axes[index, 0].plot(dates, residuals, linewidth=0.7)
            axes[index, 0].axhline(0, color="black", linewidth=0.5)
            axes[index, 0].set_title(f"{family.upper()}{order}: residuals (USD)")
            axes[index, 0].tick_params(axis="x", labelrotation=25)
            plot_acf(residuals, lags=20, zero=False, ax=axes[index, 1], bartlett_confint=False)
            axes[index, 1].set_title("Residual autocorrelation")
            axes[index, 2].hist(residuals, bins=35)
            axes[index, 2].set_title("Residual distribution (USD)")
        fig.suptitle(f"{ticker}: selected orders, validation-only cutoff {window.cutoff:%Y-%m-%d}")
        fig.tight_layout()
        directory = output / ticker.lower()
        fig.savefig(directory / "validation_residuals.png", dpi=150)
        plt.close(fig)
        pd.concat(residual_tables, ignore_index=True).to_csv(directory / "validation_residuals.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "residual_diagnostics.csv", index=False)


def stage_features(output=OUTPUT):
    orders = read_json(output / "selected_orders.json")
    final_choices, tables = {}, []
    for ticker in TICKERS:
        data = load_data(ticker)
        windows = monthly_windows(data)
        order = tuple(orders[ticker]["arimax"]["order"])
        paths = [run_candidate(ticker, data, windows, order, feature, "validation", output)
                 for feature in FEATURES]
        scores = score_paths(pd.concat(paths, ignore_index=True))
        winner = choose_candidate(scores)
        feature = next(feature for feature in FEATURES if candidate_id(order, feature) == winner)
        naive = run_candidate(ticker, data, windows, None, None, "validation", output)
        arima_order = tuple(orders[ticker]["arima"]["order"])
        arima = run_candidate(ticker, data, windows, arima_order, None, "validation", output)
        selected_path = paths[FEATURES.index(feature)]
        champion_scores = score_paths(pd.concat([naive, arima, selected_path], ignore_index=True))
        champion = choose_candidate(champion_scores)
        final_choices[ticker] = {
            "arima_order": arima_order, "arimax_order": order,
            "arimax_feature": feature, "arimax_candidate": winner,
            "validation_champion": champion,
        }
        tables.append(relative_scores(pd.concat([scores, score_paths(naive)], ignore_index=True)))
        print(f"Locked {ticker}: {final_choices[ticker]}", flush=True)
    pd.concat(tables, ignore_index=True).to_csv(output / "feature_validation_comparison.csv", index=False)
    write_json(output / "locked_choices.json", final_choices)


def stage_evaluate(output=OUTPUT):
    # The final comparison reads the saved choices; it never chooses from test errors.
    choices = read_json(output / "locked_choices.json")
    paths = []
    for ticker in TICKERS:
        data = load_data(ticker)
        windows = monthly_windows(data)
        chosen = choices[ticker]
        specifications = [
            ("naive", None, None), ("fixed_arima", (1, 1, 0), None),
            ("fixed_arimax", (1, 1, 0), FEATURES[0]),
            ("selected_arima", tuple(chosen["arima_order"]), None),
            ("selected_arimax", tuple(chosen["arimax_order"]), chosen["arimax_feature"]),
        ]
        ticker_paths = {}
        for label, order, feature in specifications:
            result = run_candidate(ticker, data, windows, order, feature, "test", output).copy()
            result["specification"] = result["candidate"]
            result["candidate"] = label
            paths.append(result)
            ticker_paths[candidate_id(order, feature)] = result
        champion = ticker_paths[chosen["validation_champion"]].copy()
        champion["candidate"] = "validation_champion"
        paths.append(champion)
    forecasts = pd.concat(paths, ignore_index=True)
    forecasts.to_csv(output / "test_forecasts.csv", index=False, date_format="%Y-%m-%d")
    scores = relative_scores(score_paths(forecasts))
    scores.to_csv(output / "test_metrics.csv", index=False)
    overall = scores.loc[scores["month"] == "all"]
    overall.to_csv(output / "test_overall_metrics.csv", index=False)
    fig, axis = plt.subplots(figsize=(11, 5))
    table = overall.loc[overall["candidate"].isin(["fixed_arima", "fixed_arimax", "selected_arima", "selected_arimax", "validation_champion"])]
    table.pivot(index="ticker", columns="candidate", values="mae_improvement_pct").plot.bar(ax=axis)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set(title="2025 monthly test: MAE improvement over last-close baseline",
             ylabel="MAE reduction (%) — higher is better", xlabel="Target")
    axis.legend(fontsize=8, ncol=2)
    axis.tick_params(axis="x", labelrotation=0)
    fig.tight_layout()
    fig.savefig(output / "test_baseline_comparison.png", dpi=150)
    plt.close(fig)
    print(overall.to_string(index=False), flush=True)


def verify_preservation(output=OUTPUT):
    for relative, expected in read_json(output / "preserved_results.json").items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Original result changed: {relative}")
    for relative, expected in read_json(output / "protocol.json")["inputs_sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input changed: {relative}")


STAGES = {
    "monthly": stage_monthly, "select": stage_select, "compare": stage_compare,
    "diagnostics": stage_diagnostics, "features": stage_features, "evaluate": stage_evaluate,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", *STAGES], default="all")
    parser.add_argument("--output", type=Path, default=OUTPUT,
                        help="New or compatible experiment directory (saved monthly_v1 stays unchanged).")
    args = parser.parse_args()
    output = args.output.resolve()
    initialize(output)
    stages = STAGES.items() if args.stage == "all" else [(args.stage, STAGES[args.stage])]
    for name, run in stages:
        print(f"Starting {name}", flush=True)
        run(output)
        verify_preservation(output)
        print(f"Completed {name}; original data/results preserved.", flush=True)


if __name__ == "__main__":
    main()
