from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.vol_regime.core import build_regime_model, download_prices


def plot_outputs(df: pd.DataFrame, out_dir: Path, ticker: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    fig1 = plt.figure()
    ax1 = fig1.add_subplot(111)
    ax1.plot(df.index, df["price"])
    ax1.set_title(f"{ticker} price")
    ax1.set_xlabel("date")
    ax1.set_ylabel("price")
    fig1.tight_layout()
    fig1.savefig(out_dir / "price.png", dpi=160)
    plt.close(fig1)

    fig2 = plt.figure()
    ax2 = fig2.add_subplot(111)
    ax2.plot(df.index, df["vol"])
    ax2.set_title(f"{ticker} realised volatility")
    ax2.set_xlabel("date")
    ax2.set_ylabel("annualised vol")
    fig2.tight_layout()
    fig2.savefig(out_dir / "volatility.png", dpi=160)
    plt.close(fig2)

    fig3 = plt.figure()
    ax3 = fig3.add_subplot(111)
    ax3.plot(df.index, df["vol"])
    ax3.set_title(f"{ticker} volatility with regimes")
    ax3.set_xlabel("date")
    ax3.set_ylabel("annualised vol")

    low = df.loc[df["regime"] == 0.0, "vol"]
    mid = df.loc[df["regime"] == 1.0, "vol"]
    high = df.loc[df["regime"] == 2.0, "vol"]

    ax3.scatter(low.index, low.values, s=6)
    ax3.scatter(mid.index, mid.values, s=6)
    ax3.scatter(high.index, high.values, s=6)

    fig3.tight_layout()
    fig3.savefig(out_dir / "vol_with_regimes.png", dpi=160)
    plt.close(fig3)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Volatility regime detector")
    p.add_argument("--ticker", type=str, default="SPY")
    p.add_argument("--start", type=str, default="2010-01-01")
    p.add_argument("--end", type=str, default=None)
    p.add_argument("--vol-window", type=int, default=20)
    p.add_argument("--low-q", type=float, default=0.33)
    p.add_argument("--high-q", type=float, default=0.66)
    p.add_argument("--out", type=str, default="outputs")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    prices = download_prices(args.ticker, start=args.start, end=args.end)

    res = build_regime_model(
        prices=prices,
        price_col="Close",
        vol_window=args.vol_window,
        low_q=args.low_q,
        high_q=args.high_q,
    )

    df = pd.DataFrame(
        {
            "price": prices["Close"],
            "vol": res.vol,
            "regime": res.regime,
        }
    ).dropna()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(out_dir / "dataset_with_regimes.csv", index=True)
    res.summary.to_csv(out_dir / "regime_summary.csv", index=True)

    plot_outputs(df, out_dir=out_dir, ticker=args.ticker)

    print("Saved outputs to", out_dir.resolve())
    print("\nSummary")
    print(res.summary.to_string())


if __name__ == "__main__":
    main()
