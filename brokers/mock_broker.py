"""
Simulated broker so the full pipeline (screener -> indicators -> ETQ ->
ML -> dashboard) can be demoed and tested without a live Fyers/Angel One
account or market hours. Prices follow a mean-reverting random walk with
occasional volume/momentum bursts so that SMMA crossovers and LTQ spikes
actually occur (useful for exercising the ML feature pipeline).
"""

import random
import time
from typing import Dict, List

from .base_broker import BaseBroker
import config


class MockBroker(BaseBroker):
    name = "mock"

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)
        self._state = {}  # symbol -> dict of running state

    def connect(self) -> None:
        # Nothing to authenticate for the mock broker.
        for sym in config.get_universe():
            base_price = self._rng.uniform(config.LTP_MIN, config.LTP_MAX)
            self._state[sym] = {
                "ltp": base_price,
                "drift": 0.0,
                "burst_ticks_left": 0,
                "burst_direction": 0,
            }

    def get_quotes(self, symbols: List[str]) -> Dict[str, dict]:
        now = time.time()
        quotes = {}
        for sym in symbols:
            st = self._state.setdefault(sym, {
                "ltp": self._rng.uniform(config.LTP_MIN, config.LTP_MAX),
                "drift": 0.0,
                "burst_ticks_left": 0,
                "burst_direction": 0,
            })

            # Occasionally start a short volume/momentum burst so crossovers
            # and LTQ spikes appear for the ML pipeline to learn from.
            if st["burst_ticks_left"] <= 0 and self._rng.random() < 0.01:
                st["burst_ticks_left"] = self._rng.randint(8, 20)
                st["burst_direction"] = self._rng.choice([-1, 1])

            if st["burst_ticks_left"] > 0:
                st["burst_ticks_left"] -= 1
                move_pct = st["burst_direction"] * self._rng.uniform(0.0008, 0.003)
                ltq = int(self._rng.uniform(50_000, 400_000))  # volume spike
            else:
                move_pct = self._rng.uniform(-0.0006, 0.0006)
                ltq = int(self._rng.uniform(1_000, 40_000))

            st["ltp"] = max(1.0, st["ltp"] * (1 + move_pct))
            ltp = round(st["ltp"], 2)

            spread = max(0.05, round(ltp * 0.001, 2))
            bid_price = round(ltp - spread / 2, 2)
            ask_price = round(ltp + spread / 2, 2)

            # Bias depth quantities so a meaningful fraction of the universe
            # clears the 10,00,000 liquidity filter, like a liquid market.
            bid_qty = int(self._rng.uniform(200_000, 2_500_000))
            ask_qty = int(self._rng.uniform(200_000, 2_500_000))

            quotes[sym] = {
                "symbol": sym,
                "ltp": ltp,
                "ltq": ltq,
                "timestamp": now,
                "bid_price": bid_price,
                "bid_qty": bid_qty,
                "ask_price": ask_price,
                "ask_qty": ask_qty,
            }
        return quotes
