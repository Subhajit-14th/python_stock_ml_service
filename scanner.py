from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import warnings

from flask import Blueprint, request, jsonify
import yfinance as yf
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

scanner_bp = Blueprint("scanner", __name__)

# NSE Major Holidays (2026) — dorkar moto update korte paro
NSE_HOLIDAYS = {
    "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31",
    "2026-04-03", "2026-04-14", "2026-05-01", "2026-05-27",
    "2026-08-15", "2026-10-02", "2026-10-20", "2026-11-10",
    "2026-11-24", "2026-12-25",
}

# Fallback list (jodi universe_under_500.json na thake)
FALLBACK_UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "LT.NS",
    "AXISBANK.NS", "KOTAKBANK.NS", "SUNPHARMA.NS", "MARUTI.NS", "TITAN.NS",
    "BAJFINANCE.NS", "ASIANPAINT.NS", "HCLTECH.NS", "WIPRO.NS", "NTPC.NS",
    "POWERGRID.NS", "TATASTEEL.NS", "ADANIENT.NS", "ADANIPORTS.NS", "ONGC.NS",
    "COALINDIA.NS", "JSWSTEEL.NS", "M&M.NS", "HINDALCO.NS", "TECHM.NS",
    "DRREDDY.NS", "CIPLA.NS", "ULTRACEMCO.NS", "GRASIM.NS", "NESTLEIND.NS",
    "TRENT.NS", "BEL.NS", "HAL.NS", "TATAPOWER.NS", "ETERNAL.NS",
]

UNIVERSE_FILE = "universe_under_500.json"


def load_universe() -> list[str]:
    if os.path.exists(UNIVERSE_FILE):
        try:
            with open(UNIVERSE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                tickers = [
                    item["ticker"]
                    for item in data
                    if isinstance(item, dict) and "ticker" in item
                ]
                if tickers:
                    return tickers
        except Exception:
            pass
    return FALLBACK_UNIVERSE


def get_next_trading_day(last_candle_date_str: str) -> str:
    last_date = datetime.strptime(last_candle_date_str, "%Y-%m-%d").date()
    today_ist = datetime.now(ZoneInfo("Asia/Kolkata")).date()

    base_date = max(last_date, today_ist)
    d = base_date + timedelta(days=1)

    while d.weekday() >= 5 or d.strftime("%Y-%m-%d") in NSE_HOLIDAYS:
        d += timedelta(days=1)
    return d.strftime("%Y-%m-%d (%A)")


def score_stock(ticker: str, nifty_ret_1d: float, max_price: float = 500.0) -> dict | None:
    try:
        df = yf.download(ticker, period="1y", interval="1d", progress=False)
        if df is None or df.empty or len(df) < 100:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna().copy()

        latest_close = float(df["Close"].iloc[-1])
        if latest_close <= 0 or latest_close > max_price:
            return None

        # Technicals
        df["RSI"] = RSIIndicator(df["Close"], window=14).rsi()
        df["EMA_20"] = EMAIndicator(df["Close"], window=20).ema_indicator()
        df["EMA_50"] = EMAIndicator(df["Close"], window=50).ema_indicator()
        df["DIST_EMA20"] = (df["Close"] - df["EMA_20"]) / df["EMA_20"]
        df["RETURN_1D"] = df["Close"].pct_change()
        df["BODY_PCT"] = (df["Close"] - df["Open"]) / df["Open"]
        df["VOL_RATIO"] = df["Volume"] / df["Volume"].rolling(20).mean()
        df["ATR"] = AverageTrueRange(
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            window=14,
        ).average_true_range()
        df["TARGET"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

        features = ["RSI", "DIST_EMA20", "RETURN_1D", "BODY_PCT", "VOL_RATIO"]
        df[features] = df[features].replace([np.inf, -np.inf], np.nan)

        clean_latest = df.dropna(subset=features)
        if clean_latest.empty:
            return None
        latest = clean_latest.iloc[-1]

        last_date_str = pd.Timestamp(clean_latest.index[-1]).strftime("%Y-%m-%d")
        next_trading_day = get_next_trading_day(last_date_str)

        train_df = df.dropna(subset=features + ["TARGET"]).iloc[:-1]
        if len(train_df) < 80:
            return None

        # Quick ML Probability (XGB + RF) — single-thread for Render 512MB RAM safety
        X, y = train_df[features], train_df["TARGET"]
        xgb = XGBClassifier(
            n_estimators=60,
            max_depth=3,
            learning_rate=0.05,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
        )
        rf = RandomForestClassifier(
            n_estimators=60,
            max_depth=4,
            random_state=42,
            n_jobs=1,
        )
        xgb.fit(X, y)
        rf.fit(X, y)

        latest_X = clean_latest[features].iloc[[-1]]
        up_prob = (
            float(xgb.predict_proba(latest_X)[0][1])
            + float(rf.predict_proba(latest_X)[0][1])
        ) / 2.0

        # ATR-based Expected Move Estimate
        atr_val = float(latest["ATR"]) if pd.notna(latest["ATR"]) else latest_close * 0.015
        expected_gain_rs = round(atr_val * 0.8, 2)
        expected_gain_pct = round((expected_gain_rs / latest_close) * 100, 2)
        expected_target = round(latest_close + expected_gain_rs, 2)
        expected_stop_loss = round(latest_close - (atr_val * 0.6), 2)

        # Pro-Trader Score (0 - 100)
        score = 0
        reasons = []

        if latest["Close"] > latest["EMA_20"] > latest["EMA_50"]:
            score += 25
            reasons.append("Strong Uptrend (Above EMA20 & EMA50)")
        elif latest["Close"] > latest["EMA_20"]:
            score += 12
            reasons.append("Above EMA20")

        if 50 <= latest["RSI"] <= 70:
            score += 20
            reasons.append(f"Healthy RSI ({round(latest['RSI'], 1)})")

        if latest["BODY_PCT"] > 0.005:
            score += 15
            reasons.append("Strong Green Candle")

        if latest["VOL_RATIO"] >= 1.5:
            score += 20
            reasons.append(f"Volume Spike ({round(latest['VOL_RATIO'], 1)}x)")
        elif latest["VOL_RATIO"] >= 1.1:
            score += 10

        if latest["RETURN_1D"] > nifty_ret_1d:
            score += 10
            reasons.append("Outperformed Nifty 50")

        if up_prob >= 0.60:
            score += 10
            reasons.append(f"ML Bullish ({round(up_prob * 100, 1)}%)")

        return {
            "symbol": ticker.replace(".NS", ""),
            "ticker": ticker,
            "data_as_of": last_date_str,
            "prediction_for_date": next_trading_day,
            "price": round(float(latest["Close"]), 2),
            "change_1d_pct": round(float(latest["RETURN_1D"]) * 100, 2),
            "rsi": round(float(latest["RSI"]), 1),
            "vol_ratio": round(float(latest["VOL_RATIO"]), 2),
            "atr": round(atr_val, 2),
            "expected_gain_rs": expected_gain_rs,
            "expected_gain_pct": expected_gain_pct,
            "expected_target": expected_target,
            "expected_stop_loss": expected_stop_loss,
            "ml_up_probability": round(up_prob * 100, 1),
            "pro_score": score,
            "reasons": reasons,
        }
    except Exception:
        return None


@scanner_bp.route("/scan-top", methods=["GET"])
def scan_top():
    limit = int(request.args.get("limit", 15))
    max_price = float(request.args.get("max_price", 500.0))
    min_score = float(request.args.get("min_score", 70))
    min_prob = float(request.args.get("min_prob", 60))

    try:
        universe = load_universe()

        nifty = yf.download("^NSEI", period="1mo", interval="1d", progress=False)
        nifty_ret_1d = 0.0
        nifty_last_date = None
        next_trading_day = None

        if nifty is not None and not nifty.empty:
            if isinstance(nifty.columns, pd.MultiIndex):
                nifty.columns = nifty.columns.get_level_values(0)
            pct = nifty["Close"].pct_change().dropna()
            if not pct.empty:
                nifty_ret_1d = float(pct.iloc[-1])
                nifty_last_date = pd.Timestamp(pct.index[-1]).strftime("%Y-%m-%d")
                next_trading_day = get_next_trading_day(nifty_last_date)

        results = []
        skipped = []
        # Render 512MB RAM free tier-e memory spike erate max_workers=3
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(score_stock, ticker, nifty_ret_1d, max_price): ticker
                for ticker in universe
            }
            for future in as_completed(futures):
                ticker = futures[future]
                res = future.result()
                if res:
                    if res["pro_score"] >= min_score and res["ml_up_probability"] >= min_prob:
                        results.append(res)
                else:
                    skipped.append(ticker)

        results.sort(
            key=lambda x: (x["pro_score"], x["ml_up_probability"]),
            reverse=True,
        )
        return jsonify({
            "status": "success",
            "universe_source": UNIVERSE_FILE if os.path.exists(UNIVERSE_FILE) else "fallback",
            "universe_scanned": len(universe),
            "filters": {
                "max_price": max_price,
                "min_pro_score": min_score,
                "min_ml_up_probability": min_prob,
            },
            "data_as_of": nifty_last_date,
            "prediction_for_date": next_trading_day,
            "count": min(limit, len(results)),
            "skipped_count": len(skipped),
            "data": results[:limit],
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500