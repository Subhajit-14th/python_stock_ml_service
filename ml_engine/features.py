import yfinance as yf
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD
from ta.volatility import AverageTrueRange, BollingerBands

FEATURES = [
    "RSI", "DIST_EMA20", "DIST_EMA50", "EMA_CROSS", "MACD_HIST",
    "ATR_PCT", "BB_POS", "RETURN_1D", "RETURN_3D", "RETURN_5D",
    "BODY_PCT", "VOL_RATIO", "NIFTY_RET_1D", "NIFTY_RET_5D", "STOCK_VS_NIFTY",
    "VIX_LEVEL", "VIX_RET_1D", "USDINR_RET_1D",
]


def normalize_symbol(symbol: str) -> str:
    s = symbol.strip().upper()
    if s.endswith(".NS") or s.endswith(".BO"):
        return s
    return f"{s}.NS"


def flatten_df(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna().copy()


def build_features(ticker: str):
    raw_stock = yf.download(ticker, period="5y", interval="1d", progress=False)
    df = flatten_df(raw_stock)
    if df.empty or len(df) < 200:
        raise ValueError(f"Enough historical data not found for {ticker}")

    # Nifty 50 (Market Regime)
    raw_nifty = yf.download("^NSEI", period="5y", interval="1d", progress=False)
    nifty = flatten_df(raw_nifty)
    if not nifty.empty:
        nifty["NIFTY_RET_1D"] = nifty["Close"].pct_change()
        nifty["NIFTY_RET_5D"] = nifty["Close"].pct_change(5)
        df = df.join(nifty[["NIFTY_RET_1D", "NIFTY_RET_5D"]], how="left")
    else:
        df["NIFTY_RET_1D"] = 0.0
        df["NIFTY_RET_5D"] = 0.0

    # India VIX (Fear / Volatility Index)
    raw_vix = yf.download("^INDIAVIX", period="5y", interval="1d", progress=False)
    vix = flatten_df(raw_vix)
    if not vix.empty:
        vix["VIX_LEVEL"] = vix["Close"]
        vix["VIX_RET_1D"] = vix["Close"].pct_change()
        df = df.join(vix[["VIX_LEVEL", "VIX_RET_1D"]], how="left")
    else:
        df["VIX_LEVEL"] = 0.0
        df["VIX_RET_1D"] = 0.0

    # USD/INR (Currency pressure)
    raw_usd = yf.download("USDINR=X", period="5y", interval="1d", progress=False)
    usd = flatten_df(raw_usd)
    if not usd.empty:
        usd["USDINR_RET_1D"] = usd["Close"].pct_change()
        df = df.join(usd[["USDINR_RET_1D"]], how="left")
    else:
        df["USDINR_RET_1D"] = 0.0

    # Missing macro dates forward-fill kora (holiday mismatch erate)
    for col in ["NIFTY_RET_1D", "NIFTY_RET_5D", "VIX_LEVEL", "VIX_RET_1D", "USDINR_RET_1D"]:
        df[col] = df[col].ffill().fillna(0.0)

    # Trend & Momentum
    df["RSI"] = RSIIndicator(df["Close"], window=14).rsi()
    ema20 = EMAIndicator(df["Close"], window=20).ema_indicator()
    ema50 = EMAIndicator(df["Close"], window=50).ema_indicator()
    df["DIST_EMA20"] = (df["Close"] - ema20) / ema20
    df["DIST_EMA50"] = (df["Close"] - ema50) / ema50
    df["EMA_CROSS"] = (ema20 - ema50) / ema50
    df["MACD_HIST"] = MACD(df["Close"]).macd_diff()

    # Volatility
    atr = AverageTrueRange(df["High"], df["Low"], df["Close"], window=14).average_true_range()
    df["ATR_PCT"] = atr / df["Close"]
    bb = BollingerBands(df["Close"], window=20, window_dev=2)
    bb_high, bb_low = bb.bollinger_hband(), bb.bollinger_lband()
    df["BB_POS"] = (df["Close"] - bb_low) / (bb_high - bb_low)

    # Price Action & Volume
    df["RETURN_1D"] = df["Close"].pct_change(1)
    df["RETURN_3D"] = df["Close"].pct_change(3)
    df["RETURN_5D"] = df["Close"].pct_change(5)
    df["BODY_PCT"] = (df["Close"] - df["Open"]) / df["Open"]
    df["VOL_RATIO"] = df["Volume"] / df["Volume"].rolling(20).mean()
    df["STOCK_VS_NIFTY"] = df["RETURN_1D"] - df["NIFTY_RET_1D"]

    df["TARGET"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)

    latest_row = df[FEATURES].dropna().iloc[[-1]]
    train_df = df.dropna(subset=FEATURES + ["TARGET"]).iloc[:-1]
    if len(train_df) < 150:
        raise ValueError(f"Not enough clean rows to train for {ticker}")

    return train_df, latest_row, FEATURES