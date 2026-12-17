import argparse
import os

from twelvedata import TDClient

from stock_data import DATA_DIR, price_path, prices_from_records, read_prices, ticker_symbol


def download_pair(ticker, benchmark, start, end, data_dir=DATA_DIR, reuse_benchmark=False):
    api_key = os.getenv("TWELVE_DATA_API_KEY")
    if not api_key:
        raise ValueError("Set the TWELVE_DATA_API_KEY environment variable first.")

    client = TDClient(apikey=api_key)
    data_dir.mkdir(parents=True, exist_ok=True)
    for symbol in (ticker, benchmark):
        if symbol == benchmark and reuse_benchmark:
            read_prices(symbol, data_dir)
            print(f"Kept existing {price_path(symbol, data_dir)}")
            continue
        series = client.time_series(
            symbol=symbol, interval="1day", start_date=start,
            end_date=end, outputsize=5000,
        )
        try:
            records = series.as_json()
        except Exception:
            raise ValueError(f"{symbol}: provider request failed. Check symbol, API access and quota.") from None
        if not records or len(records) >= 5000:
            raise SystemExit(f"{symbol}: empty or potentially truncated response. Check the date range.")
        prices = prices_from_records(records, symbol)
        destination = price_path(symbol, data_dir)
        prices.to_csv(destination, index=False, date_format="%Y-%m-%d")
        print(f"Saved {len(prices)} rows to {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", type=ticker_symbol, default="NVDA")
    parser.add_argument("--benchmark", type=ticker_symbol, default="QQQ")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--reuse-benchmark", action="store_true", help="Use the saved benchmark CSV instead of downloading it again.")
    args = parser.parse_args()
    if args.ticker == args.benchmark:
        parser.error("Choose a benchmark different from the target ticker.")

    try:
        download_pair(args.ticker, args.benchmark, args.start, args.end,
                      reuse_benchmark=args.reuse_benchmark)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
