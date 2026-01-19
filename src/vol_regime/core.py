from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RegimeResult:
    prices: pd.DataFrame
    vol: pd.Series
    regime: pd.Series
    summary: pd.DataFrame


def download_prices(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    """
    Downloads price data from yfinance and returns a clean DataFrame with:
    index: DateTimeIndex
    columns: Close (preferred Adj Close if available)
    Works with yfinance MultiIndex columns: (Price field, Ticker)
    """
    import yfinance as yf

    df = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        actions=False,
    )

    if df is None or df.empty:
        raise ValueError("No data returned. Check ticker and dates.")

    df = df.copy()
    df.index = pd.to_datetime(df.index)

    # Your output is MultiIndex with levels ['Price', 'Ticker'] like ('Close', 'SPY')
    if isinstance(df.columns, pd.MultiIndex):
        if "Price" in df.columns.names:
            # Keep the Price level as columns and drop the ticker level
            df.columns = df.columns.get_level_values("Price")
        else:
            # Fallback: take first level as the field name
            df.columns = df.columns.get_level_values(0)

    df.columns = [str(c).strip() for c in df.columns]

    price_col = None
    if "Adj Close" in df.columns:
        price_col = "Adj Close"
    elif "Close" in df.columns:
        price_col = "Close"
    else:
        raise ValueError(f"Close columns not found. Columns were: {list(df.columns)}")

    out = df[[price_col]].dropna()
    out.columns = ["Close"]

    if out.empty:
        raise ValueError("Price data is empty after dropping missing values.")

    return out


def realised_volatility(price: pd.Series, window: int = 20, trading_days: int = 252) -> pd.Series:
    px = price.squeeze()
    lr = np.log(px).diff()
    rv = lr.rolling(window=window).std() * np.sqrt(trading_days)
    rv.name = f"rv_{window}"
    return rv


def classify_regime(vol: pd.Series, low_q: float = 0.33, high_q: float = 0.66) -> pd.Series:
    v = vol.dropna()
    if v.empty:
        raise ValueError("Volatility series is empty after dropping NaNs.")

    low_thr = float(v.quantile(low_q))
    high_thr = float(v.quantile(high_q))

    def label(x: float) -> float:
        if pd.isna(x):
            return np.nan
        if x <= low_thr:
            return 0.0
        if x >= high_thr:
            return 2.0
        return 1.0

    out = vol.map(label)
    out.name = "regime"
    return out


def regime_summary(daily_returns: pd.Series, regime: pd.Series) -> pd.DataFrame:
    df = pd.concat([daily_returns.rename("ret"), regime.rename("regime")], axis=1).dropna()
    if df.empty:
        raise ValueError("No overlapping returns and regime labels.")

    grouped = df.groupby("regime")["ret"]

    mean_daily = grouped.mean()
    vol_daily = grouped.std()
    n = grouped.size()

    ann_ret = mean_daily * 252
    ann_vol = vol_daily * np.sqrt(252)
    sharpe = ann_ret / ann_vol.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "count_days": n,
            "mean_daily_return": mean_daily,
            "ann_return_proxy": ann_ret,
            "ann_vol_proxy": ann_vol,
            "sharpe_proxy": sharpe,
        }
    ).sort_index()

    out.index = out.index.map({0.0: "low_vol", 1.0: "mid_vol", 2.0: "high_vol"})
    return out


def build_regime_model(
    prices: pd.DataFrame,
    price_col: str = "Close",
    vol_window: int = 20,
    low_q: float = 0.33,
    high_q: float = 0.66,
) -> RegimeResult:
    px = prices[price_col].dropna()

    vol = realised_volatility(px, window=vol_window)
    regime = classify_regime(vol, low_q=low_q, high_q=high_q)

    rets = px.pct_change().rename("ret")
    summary = regime_summary(rets, regime)

    return RegimeResult(prices=prices.copy(), vol=vol, regime=regime, summary=summary)
