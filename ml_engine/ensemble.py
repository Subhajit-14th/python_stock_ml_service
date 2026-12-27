import os
import requests
from dotenv import load_dotenv

# .env file theke environment variables load kore
load_dotenv()

LIGHT_ML_URL = os.getenv("LIGHT_ML_URL", "").rstrip("/")
HEAVY_ML_URL = os.getenv("HEAVY_ML_URL", "").rstrip("/")


def fetch_light_ml(symbol: str, timeout: int = 120) -> dict | None:
    if not LIGHT_ML_URL:
        print("[WARN] LIGHT_ML_URL .env file-e set kora nei!")
        return None
    try:
        resp = requests.get(
            f"{LIGHT_ML_URL}/predict-light",
            params={"symbol": symbol},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("status") == "success":
            return payload.get("data")
        return None
    except Exception as e:
        print(f"[WARN] Light ML API call failed for {symbol}: {e}")
        return None


def fetch_heavy_ml(symbol: str, use_chronos: bool = True, timeout: int = 180) -> dict | None:
    if not HEAVY_ML_URL:
        print("[WARN] HEAVY_ML_URL .env file-e set kora nei!")
        return None
    try:
        resp = requests.get(
            f"{HEAVY_ML_URL}/predict-heavy",
            params={"symbol": symbol, "use_chronos": str(use_chronos).lower()},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("status") == "success":
            return payload.get("data")
        return None
    except Exception as e:
        print(f"[WARN] Heavy ML API call failed for {symbol}: {e}")
        return None


def _to_pct(val):
    """0-1 probability ke 0-100 percentage-e convert kore (safe)."""
    if val is None or isinstance(val, dict):
        return None
    try:
        num = float(val)
        return round(num * 100.0, 1) if num <= 1.0 else round(num, 1)
    except (TypeError, ValueError):
        return None


def run_ensemble(symbol: str = "TCS", use_chronos: bool = True):
    # 1. Light ML (Render)
    light_data = fetch_light_ml(symbol)
    if not light_data:
        raise RuntimeError(
            f"Render Light ML Service ({LIGHT_ML_URL or 'NOT SET'}) theke data paoa jayni."
        )

    light_up_prob = float(light_data.get("light_up_prob", 50.0))
    raw_breakdown = light_data.get("breakdown", {})

    # 2. Heavy ML (Colab + Cloudflare Tunnel)
    heavy_data = fetch_heavy_ml(symbol, use_chronos=use_chronos)
    heavy_connected = heavy_data is not None

    model_breakdown = {
        "xgboost_up": raw_breakdown.get("xgb"),
        "lightgbm_up": raw_breakdown.get("lgb"),
        "catboost_up": raw_breakdown.get("cat"),
        "random_forest_up": raw_breakdown.get("rf"),
        "meta_stack_up": round(light_up_prob, 1),
    }

    price_forecast_range = None
    heavy_probs = []

    if heavy_connected:
        gru_up = _to_pct(heavy_data.get("gru_attention"))
        lstm_up = _to_pct(heavy_data.get("lstm"))
        tcn_up = _to_pct(heavy_data.get("tcn"))

        chronos_raw = heavy_data.get("chronos")
        chronos_up = None
        if isinstance(chronos_raw, dict) and "error" not in chronos_raw:
            chronos_up = _to_pct(chronos_raw.get("up_prob"))
            if all(k in chronos_raw for k in ("q10", "q50", "q90")):
                price_forecast_range = {
                    "q10": chronos_raw.get("q10"),
                    "q50": chronos_raw.get("q50"),
                    "q90": chronos_raw.get("q90"),
                }

        model_breakdown["gru_attention_up"] = gru_up
        model_breakdown["lstm_up"] = lstm_up
        model_breakdown["tcn_up"] = tcn_up
        model_breakdown["chronos_up"] = chronos_up

        heavy_probs = [p for p in (gru_up, lstm_up, tcn_up, chronos_up) if p is not None]

    # 3. Combine Light + Heavy (Weighted Average: 50% Light + 50% Heavy)
    if heavy_probs:
        heavy_avg_up = sum(heavy_probs) / len(heavy_probs)
        up_prob = (light_up_prob * 0.5) + (heavy_avg_up * 0.5)
        model_label = "Combined (Render Light ML + Colab Heavy PyTorch & Chronos)"
    else:
        up_prob = light_up_prob
        model_label = "Render Light ML (Heavy ML offline/unreachable)"

    down_prob = round(100.0 - up_prob, 1)

    if up_prob >= 56.0:
        prediction = "UP"
        confidence = "HIGH" if up_prob >= 65.0 else "MODERATE"
    elif down_prob >= 56.0:
        prediction = "DOWN"
        confidence = "HIGH" if down_prob >= 65.0 else "MODERATE"
    else:
        prediction = "SIDEWAYS"
        confidence = "LOW"

    return {
        "symbol": light_data.get("symbol", symbol),
        "prediction": prediction,
        "confidence": confidence,
        "market_regime": light_data.get("market_regime", "UNKNOWN"),
        "up_probability": round(up_prob, 1),
        "down_probability": down_prob,
        "backtest_accuracy": light_data.get("backtest_accuracy"),
        "backtest_roc_auc": light_data.get("backtest_roc_auc"),
        "price_forecast_range": price_forecast_range,
        "data_points": light_data.get("data_points"),
        "model_breakdown": model_breakdown,
        "light_ml_connected": True,
        "heavy_ml_connected": heavy_connected,
        "model": model_label,
    }