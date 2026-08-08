"""
Abstract broker interface.

Every broker adapter (mock, Fyers, Angel One) exposes the same simple
polling-based contract so the rest of the application (screener, indicators,
GUI) never needs to know which broker is behind it.

A quote dict returned by get_quotes() must contain, per symbol:
    {
        "symbol": str,
        "ltp": float,          # last traded price
        "ltq": int,            # last traded quantity (this tick's ETQ)
        "timestamp": float,    # unix epoch seconds
        "bid_price": float,
        "bid_qty": int,
        "ask_price": float,
        "ask_qty": int,
    }

Note on real-time streaming: this interface is polling-based for simplicity
and reliability in a scaffold/demo. For lower latency in production you can
replace the polling loop in gui/dashboard.py with the broker's native
WebSocket feed (Fyers: fyers_apiv3.FyersWebsocket.data_ws, Angel One:
SmartApi.smartWebSocketV2.SmartWebSocketV2) and push ticks into the same
MarketDataStore.add_tick() call used here.
"""

from abc import ABC, abstractmethod
from typing import Dict, List


class BaseBroker(ABC):
    name = "base"

    @abstractmethod
    def connect(self) -> None:
        """Authenticate / establish a session. Raise on failure."""
        raise NotImplementedError

    @abstractmethod
    def get_quotes(self, symbols: List[str]) -> Dict[str, dict]:
        """Return a dict of symbol -> quote dict (see module docstring)."""
        raise NotImplementedError

    def disconnect(self) -> None:
        """Optional cleanup hook. Default: no-op."""
        pass
