"""
Fyers broker adapter (REST polling).

Requires: pip install fyers-apiv3

Auth flow (do this ONCE, outside the app, using the helper script
`auth_helpers/fyers_login.py`) to obtain FYERS_ACCESS_TOKEN, then set it as
an environment variable before running the app:

    export FYERS_CLIENT_ID="XCXXXXXxxM-100"
    export FYERS_ACCESS_TOKEN="XCXXXXXxxM-100:eyJ0...."   # "appid:token" format

Symbols must be in Fyers format, e.g. "NSE:SBIN-EQ". This adapter converts
plain NSE trading symbols (e.g. "SBIN") to that format automatically.

NOTE: exact response field names (quotes()/depth()) should be verified
against the current docs at https://myapi.fyers.in/docsv3 before relying on
this in production -- broker APIs change their schemas over time. Defensive
.get() lookups with fallbacks are used throughout so a missing field
degrades gracefully instead of crashing the dashboard.
"""

import time
from typing import Dict, List

from .base_broker import BaseBroker
import config


def to_fyers_symbol(nse_symbol: str) -> str:
    return f"NSE:{nse_symbol.upper()}-EQ"


class FyersBroker(BaseBroker):
    name = "fyers"

    def __init__(self):
        self._fyers = None

    def connect(self) -> None:
        if not config.FYERS_CLIENT_ID or not config.FYERS_ACCESS_TOKEN:
            raise RuntimeError(
                "FYERS_CLIENT_ID / FYERS_ACCESS_TOKEN are not set. "
                "Run auth_helpers/fyers_login.py first, then export them."
            )
        try:
            from fyers_apiv3 import fyersModel
        except ImportError as e:
            raise RuntimeError("Install the broker SDK: pip install fyers-apiv3") from e

        self._fyers = fyersModel.FyersModel(
            client_id=config.FYERS_CLIENT_ID,
            token=config.FYERS_ACCESS_TOKEN,
            is_async=False,
            log_path="",
        )
        profile = self._fyers.get_profile()
        if profile.get("s") != "ok":
            raise RuntimeError(f"Fyers auth check failed: {profile}")

    def get_quotes(self, symbols: List[str]) -> Dict[str, dict]:
        if self._fyers is None:
            raise RuntimeError("Broker not connected. Call connect() first.")

        fyers_symbols = [to_fyers_symbol(s) for s in symbols]
        now = time.time()
        quotes: Dict[str, dict] = {}

        # Fyers accepts a comma-separated symbol string, batched to be safe.
        batch_size = 50
        for i in range(0, len(fyers_symbols), batch_size):
            batch = fyers_symbols[i:i + batch_size]
            resp = self._fyers.quotes(data={"symbols": ",".join(batch)})
            if resp.get("s") != "ok":
                continue
            for item in resp.get("d", []):
                v = item.get("v", {})
                fsym = item.get("n", "")
                nse_sym = fsym.split(":")[-1].replace("-EQ", "") if fsym else ""
                if not nse_sym:
                    continue

                depth = v.get("depth", {})
                bids = depth.get("buy", []) if isinstance(depth, dict) else []
                asks = depth.get("sell", []) if isinstance(depth, dict) else []
                best_bid = bids[0] if bids else {}
                best_ask = asks[0] if asks else {}

                quotes[nse_sym] = {
                    "symbol": nse_sym,
                    "ltp": float(v.get("lp", 0) or 0),
                    "ltq": int(v.get("ltq", v.get("volume", 0)) or 0),
                    "timestamp": now,
                    "bid_price": float(best_bid.get("price", v.get("bid", 0)) or 0),
                    "bid_qty": int(best_bid.get("volume", v.get("totalbuyqty", 0)) or 0),
                    "ask_price": float(best_ask.get("price", v.get("ask", 0)) or 0),
                    "ask_qty": int(best_ask.get("volume", v.get("totalsellqty", 0)) or 0),
                }
        return quotes
