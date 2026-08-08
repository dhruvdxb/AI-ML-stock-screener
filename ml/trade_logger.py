"""
Implements the assignment's "Trading Logic" section: track the trade opened
by each SMMA crossover, close it out on the opposite crossover, compute
realized P/L, and log a labeled row (profitable=1 / loss=0) that
train_model.py can later use to fit the ML model.

Buy trade:  entry = LTP at BUY signal.  exit = LTP when SMMA20 crosses back
            below SMMA120 (a SELL signal fires). PnL = exit - entry.
Sell trade: entry = LTP at SELL signal. exit = LTP when SMMA20 crosses back
            above SMMA120 (a BUY signal fires).  PnL = entry - exit.
(Both reduce to the assignment's stated "Sell LTP - Buy LTP".)
"""

import csv
import os
import time
from typing import Dict, Optional

import config
from ml.features import FEATURE_NAMES


class TradeLogger:
    def __init__(self, path: Optional[str] = None):
        # Resolved at call time (not baked in as a def-time default) so
        # tests and callers can point config.TRADE_LOG_PATH elsewhere first.
        self.path = path or config.TRADE_LOG_PATH
        self._open_trades: Dict[str, dict] = {}  # symbol -> trade dict
        self._ensure_header()

    def _ensure_header(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if not os.path.exists(self.path):
            with open(self.path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["timestamp", "symbol", "direction", "entry_price",
                     "exit_price", "pnl", "label"] + FEATURE_NAMES
                )

    def on_signal(self, symbol: str, signal: str, ltp: float,
                   features: Optional[Dict[str, float]]) -> Optional[dict]:
        """Call every time a crossover signal fires for a symbol.
        Returns the closed-trade summary dict if this signal closed an
        existing trade, else None (a new trade was opened)."""

        open_trade = self._open_trades.get(symbol)
        closed = None

        if open_trade is not None and open_trade["direction"] != signal:
            entry_price = open_trade["entry_price"]
            if open_trade["direction"] == "BUY":
                pnl = ltp - entry_price
            else:  # SELL trade: entry was the sell price, ltp now is the buy-back price
                pnl = entry_price - ltp
            label = 1 if pnl > 0 else 0

            closed = {
                "symbol": symbol,
                "direction": open_trade["direction"],
                "entry_price": entry_price,
                "exit_price": ltp,
                "pnl": pnl,
                "label": label,
            }
            self._append_row(closed, open_trade["features"])
            del self._open_trades[symbol]

        # The exit of one trade is simultaneously the entry of the opposite one.
        if features is not None:
            self._open_trades[symbol] = {
                "direction": signal,
                "entry_price": ltp,
                "entry_time": time.time(),
                "features": features,
            }

        return closed

    def _append_row(self, closed: dict, features: Dict[str, float]):
        with open(self.path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [time.time(), closed["symbol"], closed["direction"],
                 closed["entry_price"], closed["exit_price"], closed["pnl"],
                 closed["label"]] + [features.get(name, 0.0) for name in FEATURE_NAMES]
            )
