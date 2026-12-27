import io
import json
import logging
import os
import time
import warnings
import requests
import pandas as pd
import yfinance as yf
from bsedata.bse import BSE

# Unwanted yfinance delisted/empty warnings console theke bondho rakha
warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

NSE_EQUITY_CSV_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
MAX_PRICE = 500.0
BATCH_SIZE = 100
DELAY_BETWEEN_BATCH = 3
OUTPUT_JSON = "universe_all_under_500.json"
OUTPUT_CSV = "universe_all_under_500.csv"


def fetch_nse_companies() -> list[dict]:
    print("Fetching NSE listed companies...")
    headers = {"User-Agent": "Mozilla/5.0"}
    res = requests.get(NSE_EQUITY_CSV_URL, headers=headers, timeout=25)
    res.raise_for_status()
    df = pd.read_csv(io.StringIO(res.text))
    df.columns = [c.strip() for c in df.columns]

    if "SERIES" in df.columns:
        df = df[df["SERIES"].astype(str).str.strip() == "EQ"]

    companies = []
    for _, row in df.iterrows():
        sym = str(row.get("SYMBOL", "")).strip()
        if not sym:
            continue
        companies.append({
            "exchange": "NSE",
            "symbol": sym,
            "ticker": f"{sym}.NS",
            "name": str(row.get("NAME OF COMPANY", sym)).strip(),
            "isin": str(row.get("ISIN NUMBER", "")).strip(),
        })
    print(f"Found {len(companies)} NSE EQ companies.")
    return companies


def fetch_bse_companies(bse_client: BSE) -> list[dict]:
    print("Fetching BSE listed companies...")
    try:
        codes = bse_client.getScripCodes()
        companies = []
        for scrip_code, name in codes.items():
            code = str(scrip_code).strip()
            if not code:
                continue
            companies.append({
                "exchange": "BSE",
                "symbol": code,
                "ticker": f"{code}.BO",
                "name": str(name).strip(),
                "isin": "",
            })
        print(f"Found {len(companies)} BSE companies.")
        return companies
    except Exception as e:
        print(f"BSE fetch failed: {e}")
        return []


def fetch_bse_price_fallback(bse_client: BSE, scrip_code: str) -> float | None:
    """yfinance-e data na pele direct BSE server theke exact LTP ber korbe."""
    try:
        q = bse_client.getQuote(scrip_code)
        val = q.get("currentValue")
        if val is None:
            return None
        price = float(str(val).replace(",", "").strip())
        return round(price, 2) if price > 0 else None
    except Exception:
        return None


def save_outputs(data: list[dict]):
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    if data:
        pd.DataFrame(data).to_csv(OUTPUT_CSV, index=False)


def filter_under_price(
    companies: list[dict],
    bse_client: BSE,
    max_price: float = MAX_PRICE,
) -> list[dict]:
    meta_map = {c["ticker"]: c for c in companies}
    all_tickers = list(meta_map.keys())
    filtered = []
    existing_tickers = set()

    # Age theke save thaka stock thakle segulo load kore nebe (duplicate hobe na)
    if os.path.exists(OUTPUT_JSON):
        try:
            with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
                filtered = json.load(f)
                existing_tickers = {item["ticker"] for item in filtered}
            print(f"Loaded {len(filtered)} already saved stocks from {OUTPUT_JSON}")
        except Exception:
            filtered = []

    pending_tickers = [t for t in all_tickers if t not in existing_tickers]
    total = len(pending_tickers)

    for i in range(0, total, BATCH_SIZE):
        batch = pending_tickers[i : i + BATCH_SIZE]
        print(
            f"Checking prices {i + 1} to {i + len(batch)} of {total}... "
            f"(Total Saved: {len(filtered)})"
        )

        try:
            data = yf.download(
                batch,
                period="1mo",  # 5d-er bodole 1mo jate low-volume stock-er LTP-o paoa jay
                interval="1d",
                progress=False,
                threads=False,
            )

            close_df = None
            if data is not None and not data.empty and "Close" in data:
                close_df = data["Close"]
                if isinstance(close_df, pd.Series):
                    close_df = close_df.to_frame(name=batch[0])

            added_in_batch = 0
            for ticker in batch:
                last_price = None

                # 1. Prothome yfinance data check
                if close_df is not None and ticker in close_df.columns:
                    series = close_df[ticker].dropna()
                    if not series.empty:
                        last_price = round(float(series.iloc[-1]), 2)

                # 2. yfinance-e na pele ebong BSE stock hole direct BSE fallback
                if last_price is None and ticker.endswith(".BO"):
                    scrip_code = meta_map[ticker]["symbol"]
                    last_price = fetch_bse_price_fallback(bse_client, scrip_code)
                    time.sleep(0.15)  # BSE server-er opor chap komate halka pause

                if last_price is not None and 0 < last_price <= max_price:
                    item = dict(meta_map[ticker])
                    item["price"] = last_price
                    filtered.append(item)
                    existing_tickers.add(ticker)
                    added_in_batch += 1

            # Protita batch sesh hole save kore rakhbe
            if added_in_batch > 0:
                save_outputs(filtered)

        except Exception as e:
            msg = str(e)
            print(f"Batch {i + 1} error: {msg}")
            if "Rate" in msg or "429" in msg:
                print("Rate limit hit! Waiting 30 seconds before continuing...")
                time.sleep(30)
            continue

        time.sleep(DELAY_BETWEEN_BATCH)

    return filtered


def main():
    bse_client = BSE(update_codes=True)
    nse_list = fetch_nse_companies()
    bse_list = fetch_bse_companies(bse_client)

    combined = nse_list + bse_list
    print(f"Total NSE + BSE companies to check: {len(combined)}")

    under_500 = filter_under_price(combined, bse_client, max_price=MAX_PRICE)
    save_outputs(under_500)

    print(f"\nDone! Saved {len(under_500)} stocks (price <= ₹{MAX_PRICE})")
    print(f"Files: {OUTPUT_JSON} & {OUTPUT_CSV}")


if __name__ == "__main__":
    main()