"""
Central configuration for the AI/ML Stock Screener.

IMPORTANT: Never hardcode real API keys, secrets, passwords, or access tokens
in this file. Load them from environment variables or a local, git-ignored
`.env` / `secrets.json` file that you do NOT submit with the assignment.
"""

import os

# ---------------------------------------------------------------------------
# Broker selection: "mock" | "fyers" | "angelone"
# ---------------------------------------------------------------------------
BROKER = os.environ.get("SCREENER_BROKER", "mock")

# ---------------------------------------------------------------------------
# Screening thresholds (from the assignment spec)
# ---------------------------------------------------------------------------
LTP_MIN = 30.0
LTP_MAX = 500.0
MIN_BID_QTY = 1_000_000
MIN_ASK_QTY = 1_000_000

# ---------------------------------------------------------------------------
# Technical indicator settings
# ---------------------------------------------------------------------------
SMMA_FAST = 20
SMMA_SLOW = 120
BAR_INTERVAL_SECONDS = 2  # 1-minute bars used to build the SMMA series

# ---------------------------------------------------------------------------
# ETQ / average price lookback windows (minutes)
# ---------------------------------------------------------------------------
ETQ_WINDOWS_MIN = [5, 20, 60]
AVG_PRICE_WINDOWS_MIN = [20, 60]

# LTQ momentum feature windows (minutes) - "sudden increase in LTQ" detector
LTQ_SHORT_WINDOW_MIN = 2
LTQ_LONG_WINDOW_MIN = 5

# ---------------------------------------------------------------------------
# Dashboard refresh
# ---------------------------------------------------------------------------
REFRESH_INTERVAL_SEC = 1

# ---------------------------------------------------------------------------
# ML
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "data", "model.pkl")
TRADE_LOG_PATH = os.path.join(os.path.dirname(__file__), "data", "trade_log.csv")
MIN_TRAINING_SAMPLES = 30  # below this, fall back to the rule-based scorer

# ---------------------------------------------------------------------------
# Default NSE equity universe (liquid large/mid caps commonly in the
# Rs 30-500 band). Replace/extend this by pointing NSE_SYMBOL_FILE at a CSV
# with one column "symbol" containing the full NSE equity list if you want
# complete market coverage instead of this representative sample.
# ---------------------------------------------------------------------------
NSE_SYMBOL_FILE = os.environ.get("NSE_SYMBOL_FILE", "")

DEFAULT_NSE_UNIVERSE = [
    "IDEA", "YESBANK", "SUZLON", "IDFCFIRSTB", "PNB", "BANKBARODA",
    "IOC", "ONGC", "GAIL", "NHPC", "SAIL", "NATIONALUM", "HUDCO",
    "IRFC", "RVNL", "NBCC", "UCOBANK", "BANKINDIA", "CENTRALBK",
    "MAHABANK", "IOB", "PFC", "RECLTD", "CANBK", "UNIONBANK",
    "TATASTEEL", "VEDL", "HINDCOPPER", "NALCO", "JINDALSTEL",
    "ASHOKLEY", "TATAMOTORS", "TATAPOWER", "TRIDENT", "RTNPOWER",
    "IRCTC", "ZOMATO", "PAYTM", "IEX", "GMRINFRA", "JPPOWER",
    "SOUTHBANK", "FEDERALBNK", "RBLBANK", "INDUSTOWER", "DELTACORP",
    "BHEL", "NMDC", "MOIL", "HINDALCO", "APOLLOTYRE", "MRPL",
    "CHENNPETRO", "GNFC", "GSFC", "DEEPAKFERT", "RAIN", "IFCI",
]

# ---------------------------------------------------------------------------
# Broker credentials -- READ FROM ENVIRONMENT ONLY. Do not put real values
# here. Set these in your shell / .env before running with a live broker:
#
#   Fyers:     FYERS_CLIENT_ID, FYERS_ACCESS_TOKEN
#   Angel One: ANGEL_API_KEY, ANGEL_CLIENT_CODE, ANGEL_PIN, ANGEL_TOTP_SECRET
# ---------------------------------------------------------------------------
FYERS_CLIENT_ID = os.environ.get("FYERS_CLIENT_ID", "")
FYERS_ACCESS_TOKEN = os.environ.get("FYERS_ACCESS_TOKEN", "")

ANGEL_API_KEY = os.environ.get("ANGEL_API_KEY", "")
ANGEL_CLIENT_CODE = os.environ.get("ANGEL_CLIENT_CODE", "")
ANGEL_PIN = os.environ.get("ANGEL_PIN", "")
ANGEL_TOTP_SECRET = os.environ.get("ANGEL_TOTP_SECRET", "")


def get_universe():
    """Return the list of NSE trading symbols to scan."""
    if NSE_SYMBOL_FILE and os.path.exists(NSE_SYMBOL_FILE):
        import csv
        with open(NSE_SYMBOL_FILE, newline="") as f:
            reader = csv.DictReader(f)
            return [row["symbol"].strip().upper() for row in reader if row.get("symbol")]
    return DEFAULT_NSE_UNIVERSE
