from pathlib import Path
import time
from flask import Blueprint, jsonify, request
from nse import NSE

movers_bp = Blueprint("market_movers", __name__)

# Lazy client: import-er somoy run hobe na, shudhu API call hole toiri hobe
_nse_client = None

# In-memory cache (60 seconds) — NSE rate-limit erate
_cache = {}
CACHE_TTL_SECONDS = 60


def _get_nse():
    global _nse_client
    if _nse_client is None:
        _nse_client = NSE(download_folder=Path(__file__).parent)
    return _nse_client


def _first_present(row: dict, *keys):
    for k in keys:
        if row.get(k) is not None:
            return row[k]
    return None


def _to_float(val):
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def get_index_data(index_name: str = "NIFTY 500"):
    key = f"index_{index_name}"
    now = time.time()
    entry = _cache.get(key)
    if entry and (now - entry["ts"]) < CACHE_TTL_SECONDS:
        return entry["data"], True

    data = _get_nse().list_equity_stocks_by_index(index_name)
    _cache[key] = {"data": data, "ts": now}
    return data, False


def format_movers(items):
    """Kono limit chara puro list-take clean JSON list-e convert kore."""
    if isinstance(items, dict):
        items = items.get("data", [])
    if not isinstance(items, list):
        return []

    return [
        {
            "symbol": row.get("symbol", ""),
            "ltp": _first_present(row, "lastPrice", "ltp"),
            "open": _first_present(row, "open", "open_price"),
            "high": _first_present(row, "dayHigh", "high_price"),
            "low": _first_present(row, "dayLow", "low_price"),
            "prev_close": _first_present(row, "previousClose", "prev_price"),
            "change_pct": _first_present(row, "pChange", "perChange"),
            "volume": _first_present(row, "totalTradedVolume", "trade_quantity"),
        }
        for row in items
    ]


@movers_bp.route("/market-movers", methods=["GET"])
def market_movers():
    """Route unchanged: kono limit chara sob Gainers ar sob Losers return kore."""
    index_name = request.args.get("index", default="NIFTY 500", type=str)

    try:
        raw_index, is_cached = get_index_data(index_name)
        all_rows = raw_index.get("data", []) if isinstance(raw_index, dict) else (raw_index or [])

        raw_gainers = []
        raw_losers = []
        for row in all_rows:
            pct = _to_float(_first_present(row, "pChange", "perChange"))
            if pct is None:
                continue
            if pct > 0:
                raw_gainers.append((pct, row))
            elif pct < 0:
                raw_losers.append((pct, row))

        # Gainers: sobtheke beshi +ve upore | Losers: sobtheke beshi -ve upore
        raw_gainers.sort(key=lambda x: x[0], reverse=True)
        raw_losers.sort(key=lambda x: x[0])

        gainers = format_movers([r for _, r in raw_gainers])
        losers = format_movers([r for _, r in raw_losers])

        data_as_of = None
        if isinstance(raw_index, dict):
            data_as_of = raw_index.get("timestamp") or raw_index.get("lastUpdateTime")

        return jsonify({
            "status": "success",
            "index": index_name,
            "data_as_of": data_as_of,
            "cached": is_cached,
            "gainers": gainers,
            "losers": losers,
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500