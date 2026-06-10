#!/usr/bin/env python3
"""Bull flag scanner — scans tickers for bull flag setups."""

import argparse
import sys
import warnings
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import yfinance as yf
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "yfinance", "-q"])
    import yfinance as yf


def fetch_data(ticker: str, days: int = 60) -> pd.DataFrame | None:
    try:
        df = yf.download(ticker, period=f"{days}d", interval="1d", progress=False, auto_adjust=True)
        if df.empty or len(df) < 20:
            return None
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.columns = ["open", "high", "low", "close", "volume"]
        df.dropna(inplace=True)
        return df
    except Exception:
        return None


def rolling_20d_vol_avg(df: pd.DataFrame) -> pd.Series:
    return df["volume"].rolling(20).mean()


def find_flagpole(df: pd.DataFrame, vol_avg: pd.Series, lookback: int = 15):
    """
    Find the best flagpole in the last `lookback` bars.
    Returns (pole_start_idx, pole_end_idx, pole_pct) or None.
    """
    n = len(df)
    start_search = max(0, n - lookback - 5)
    best = None

    for end in range(start_search + 5, n):
        for window in range(3, 6):  # 3–5 bar windows
            start = end - window
            if start < 0:
                continue
            low_price = df["low"].iloc[start]
            high_price = df["high"].iloc[end]
            if low_price <= 0:
                continue
            pole_pct = (high_price - low_price) / low_price * 100
            if pole_pct < 8:
                continue
            # Volume check: avg volume of pole bars vs 20d avg at pole start
            pole_vols = df["volume"].iloc[start:end + 1]
            ref_vol = vol_avg.iloc[start]
            if ref_vol <= 0 or pole_vols.mean() < 1.5 * ref_vol:
                continue
            if best is None or pole_pct > best[2]:
                best = (start, end, pole_pct, low_price, high_price)

    return best


def analyze_flag(df: pd.DataFrame, pole_end: int, pole_low: float, pole_high: float):
    """
    Analyze consolidation bars after the pole.
    Returns (flag_len, retrace_pct, vol_contraction, flag_high, status) or None.
    """
    n = len(df)
    remaining = n - pole_end - 1
    if remaining < 3:
        return None

    flag_len = min(remaining, 10)
    if flag_len < 3:
        return None

    flag_bars = df.iloc[pole_end + 1: pole_end + 1 + flag_len]
    pole_bars = df.iloc[max(0, pole_end - 4): pole_end + 1]

    pole_height = pole_high - pole_low
    flag_low = flag_bars["low"].min()
    retrace = (pole_high - flag_low) / pole_height * 100 if pole_height > 0 else 999

    if retrace >= 40:
        return None

    flag_high = flag_bars["high"].max()
    pole_vol_avg = pole_bars["volume"].mean()
    flag_vol_avg = flag_bars["volume"].mean()
    vol_contraction = flag_vol_avg / pole_vol_avg if pole_vol_avg > 0 else 1.0

    if vol_contraction >= 1.0:
        return None  # volume should be contracting

    latest_close = df["close"].iloc[-1]
    status = "triggered" if latest_close > flag_high else "forming"

    return flag_len, retrace, vol_contraction, flag_high, status


def scan_ticker(ticker: str, min_price: float) -> dict | None:
    df = fetch_data(ticker)
    if df is None:
        print(f"  [SKIP] {ticker}: insufficient data")
        return None

    if df["close"].iloc[-1] < min_price:
        print(f"  [SKIP] {ticker}: price below ${min_price:.2f}")
        return None

    vol_avg = rolling_20d_vol_avg(df)
    pole = find_flagpole(df, vol_avg)
    if pole is None:
        print(f"  [SKIP] {ticker}: no valid flagpole found")
        return None

    pole_start, pole_end, pole_pct, pole_low, pole_high = pole
    flag = analyze_flag(df, pole_end, pole_low, pole_high)
    if flag is None:
        print(f"  [SKIP] {ticker}: no valid flag consolidation")
        return None

    flag_len, retrace_pct, vol_contraction, flag_high, status = flag
    return {
        "Ticker": ticker,
        "Pole %": round(pole_pct, 1),
        "Flag Days": flag_len,
        "Retrace %": round(retrace_pct, 1),
        "Vol Contraction": round(vol_contraction, 2),
        "Status": status,
    }


def print_table(results: list[dict]) -> None:
    if not results:
        print("\nNo bull flag setups found.")
        return

    cols = ["Ticker", "Pole %", "Flag Days", "Retrace %", "Vol Contraction", "Status"]
    col_w = {c: max(len(c), max(len(str(r[c])) for r in results)) for c in cols}

    header = "  ".join(c.ljust(col_w[c]) for c in cols)
    sep = "  ".join("-" * col_w[c] for c in cols)
    print(f"\n{'=' * len(header)}")
    print(header)
    print(sep)
    for r in results:
        row = "  ".join(str(r[c]).ljust(col_w[c]) for c in cols)
        print(row)
    print(f"{'=' * len(header)}\n")


def main():
    parser = argparse.ArgumentParser(description="Bull flag scanner")
    parser.add_argument("--min-price", type=float, default=10.0, help="Skip stocks below this price (default: 10)")
    parser.add_argument("--tickers", default="tickers.txt", help="Path to tickers file (default: tickers.txt)")
    args = parser.parse_args()

    try:
        with open(args.tickers) as f:
            tickers = [line.strip().upper() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Error: {args.tickers} not found.")
        sys.exit(1)

    print(f"Scanning {len(tickers)} tickers (min price: ${args.min_price})...\n")
    results = []
    for ticker in tickers:
        result = scan_ticker(ticker, args.min_price)
        if result:
            results.append(result)

    print_table(results)

    if results:
        df_out = pd.DataFrame(results)
        df_out.to_csv("results.csv", index=False)
        print(f"Results saved to results.csv ({len(results)} setup(s) found)")
    else:
        print("No results to save.")


if __name__ == "__main__":
    main()
