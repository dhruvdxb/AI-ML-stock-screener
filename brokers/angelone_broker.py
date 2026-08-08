"""
Angel One (SmartAPI) broker adapter (REST polling).

Requires: pip install smartapi-python pyotp

Setup:
    1. Get an API key from https://smartapi.angelone.in/
    2. Enable TOTP 2FA on your account and save the TOTP secret.
    3. Export credentials (never hardcode them):
        export ANGEL_API_KEY="..."
        export ANGEL_CLIENT_CODE="..."
        export ANGEL_PIN="..."
        export ANGEL_TOTP_SECRET="..."

Angel One's REST quote API needs each symbol's numeric "symboltoken", not
just its trading symbol. This adapter expects a token map (symbol ->
symboltoken); download Angel One's instrument master JSON once and point
ANGEL_INSTRUMENT_MAP at the derived CSV (columns: symbol,token) -- see
README for the one-line snippet to build it.

NOTE: verify exact request/response field names against the live SmartAPI
docs before production use; this adapter uses defensive .get() lookups so
a schema drift degrades gracefully instead of crashing the dashboard.
"""

import csv
import os
import time
from typing import Dict, List

from .base_broker import BaseBroker
import config

ANGEL_INSTRUMENT_MAP = os.environ.get("ANGEL_INSTRUMENT_MAP", "")


class AngelOneBroker(BaseBroker):
    name = "angelone"

    def __init__(self):
        self._smart = None
        self._token_map = {}

    def _load_token_map(self):
        if ANGEL_INSTRUMENT_MAP and os.path.exists(ANGEL_INSTRUMENT_MAP):
            with open(ANGEL_INSTRUMENT_MAP, newline="") as f:
                for row in csv.DictReader(f):
                    self._token_map[row["symbol"].upper()] = row["token"]

    def connect(self) -> None:
        required = [config.ANGEL_API_KEY, config.ANGEL_CLIENT_CODE,
                    config.ANGEL_PIN, config.ANGEL_TOTP_SECRET]
        if not all(required):
            raise RuntimeError(
                "ANGEL_API_KEY / ANGEL_CLIENT_CODE / ANGEL_PIN / "
                "ANGEL_TOTP_SECRET are not all set in the environment."
            )
        try:
            from SmartApi import SmartConnect
            import pyotp
        except ImportError as e:
            raise RuntimeError(
                "Install the broker SDK: pip install smartapi-python pyotp"
            ) from e

        self._smart = SmartConnect(api_key=config.ANGEL_API_KEY)
        totp = pyotp.TOTP(config.ANGEL_TOTP_SECRET).now()
        session = self._smart.generateSession(config.ANGEL_CLIENT_CODE, config.ANGEL_PIN, totp)
        if not session.get("status"):
            raise RuntimeError(f"Angel One login failed: {session}")

        self._load_token_map()

    def get_quotes(self, symbols: List[str]) -> Dict[str, dict]:
        if self._smart is None:
            raise RuntimeError("Broker not connected. Call connect() first.")

        now = time.time()
        quotes: Dict[str, dict] = {}

        tokens = []
        sym_by_token = {}
        for s in symbols:
            token = self._token_map.get(s.upper())
            if token:
                tokens.append(token)
                sym_by_token[token] = s.upper()

        if not tokens:
            return quotes  # no instrument map loaded -- nothing resolvable

        # marketData("FULL", {"NSE": [tokens...]}) returns LTP + depth in one call
        resp = self._smart.marketData(mode="FULL", exchangeTokens={"NSE": tokens})
        if not resp.get("status"):
            return quotes

        for item in resp.get("data", {}).get("fetched", []):
            token = item.get("symbolToken", "")
            sym = sym_by_token.get(token)
            if not sym:
                continue
            depth = item.get("depth", {})
            buy = depth.get("buy", [{}])
            sell = depth.get("sell", [{}])
            best_bid = buy[0] if buy else {}
            best_ask = sell[0] if sell else {}

            quotes[sym] = {
                "symbol": sym,
                "ltp": float(item.get("ltp", 0) or 0),
                "ltq": int(item.get("lastTradeQty", item.get("tradeVolume", 0)) or 0),
                "timestamp": now,
                "bid_price": float(best_bid.get("price", 0) or 0),
                "bid_qty": int(best_bid.get("quantity", 0) or 0),
                "ask_price": float(best_ask.get("price", 0) or 0),
                "ask_qty": int(best_ask.get("quantity", 0) or 0),
            }
        return quotes
