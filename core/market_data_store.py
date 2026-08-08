"""
In-memory rolling store of tick + minute-bar data per symbol.

Responsible for everything the assignment's "Technical Indicators" and
"ETQ / Average Price" sections need:
  - SMMA(20) / SMMA(120) computed on 1-minute bar closes
  - Crossover detection (BUY / SELL)
  - Exchange Traded Quantity (ETQ) summed over 5 / 20 / 60 minute windows
  - Average LTP over 20 / 60 minute windows
  - LTQ momentum features (avg LTQ last 2 min vs last 5 min) for the ML model
"""

from collections import deque
from typing import Deque, Dict, List, Optional

import config
from core.indicators import compute_smma_series, CrossoverDetector

MAX_TICKS_PER_SYMBOL = 20_000  # ~ a full trading day of ticks, capped for memory
MAX_BARS_PER_SYMBOL = max(config.SMMA_SLOW * 3, 400)


class SymbolData:
    __slots__ = ("ticks", "bars", "bar_start", "bar_close",
                 "smma_fast", "smma_slow", "detector", "last_signal")

    def __init__(self):
        self.ticks: Deque[dict] = deque(maxlen=MAX_TICKS_PER_SYMBOL)
        self.bars: Deque[float] = deque(maxlen=MAX_BARS_PER_SYMBOL)  # bar closes
        self.bar_start: Optional[int] = None
        self.bar_close: Optional[float] = None
        self.smma_fast: Optional[float] = None
        self.smma_slow: Optional[float] = None
        self.detector = CrossoverDetector()
        self.last_signal: Optional[str] = None


class MarketDataStore:
    def __init__(self):
        self._data: Dict[str, SymbolData] = {}

    def _get(self, symbol: str) -> SymbolData:
        sd = self._data.get(symbol)
        if sd is None:
            sd = SymbolData()
            self._data[symbol] = sd
        return sd

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------
    def add_tick(self, quote: dict) -> Optional[str]:
        """Feed one quote in. Returns a crossover signal ("BUY"/"SELL") if
        this tick closed a new 1-minute bar that produced one, else None."""
        symbol = quote["symbol"]
        sd = self._get(symbol)
        sd.ticks.append(quote)

        ts = quote["timestamp"]
        bucket = int(ts // config.BAR_INTERVAL_SECONDS)
        signal = None

        if sd.bar_start is None:
            sd.bar_start = bucket
            sd.bar_close = quote["ltp"]
        elif bucket != sd.bar_start:
            # Previous bar finished -> commit its close, recompute SMMA
            sd.bars.append(sd.bar_close)
            signal = self._recompute_smma_and_signal(sd)
            sd.bar_start = bucket
            sd.bar_close = quote["ltp"]
        else:
            sd.bar_close = quote["ltp"]

        return signal

    def _recompute_smma_and_signal(self, sd: SymbolData) -> Optional[str]:
        closes = list(sd.bars)
        fast_series = compute_smma_series(closes, config.SMMA_FAST)
        slow_series = compute_smma_series(closes, config.SMMA_SLOW)
        sd.smma_fast = fast_series[-1] if fast_series else None
        sd.smma_slow = slow_series[-1] if slow_series else None
        signal = sd.detector.update(sd.smma_fast, sd.smma_slow)
        if signal:
            sd.last_signal = signal
        return signal

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def get_latest(self, symbol: str) -> Optional[dict]:
        sd = self._data.get(symbol)
        if sd and sd.ticks:
            return sd.ticks[-1]
        return None

    def get_smma(self, symbol: str):
        sd = self._data.get(symbol)
        if not sd:
            return None, None
        return sd.smma_fast, sd.smma_slow

    def get_last_signal(self, symbol: str) -> Optional[str]:
        sd = self._data.get(symbol)
        return sd.last_signal if sd else None

    def _ticks_in_window(self, symbol: str, minutes: float) -> List[dict]:
        """Ticks within the last `minutes`, anchored to this symbol's most
        recent tick timestamp (not wall-clock time). This keeps windowing
        correct whether ticks are arriving live, replaying historical data,
        or running through an accelerated-clock simulation/backtest."""
        sd = self._data.get(symbol)
        if not sd or not sd.ticks:
            return []
        latest_ts = sd.ticks[-1]["timestamp"]
        cutoff = latest_ts - minutes * 60
        return [t for t in sd.ticks if t["timestamp"] >= cutoff]

    def get_etq(self, symbol: str, minutes: float) -> int:
        """Total quantity executed at the exchange in the last N minutes."""
        return sum(t["ltq"] for t in self._ticks_in_window(symbol, minutes))

    def get_avg_price(self, symbol: str, minutes: float) -> Optional[float]:
        ticks = self._ticks_in_window(symbol, minutes)
        if not ticks:
            return None
        return sum(t["ltp"] for t in ticks) / len(ticks)

    def get_avg_ltq(self, symbol: str, minutes: float) -> float:
        ticks = self._ticks_in_window(symbol, minutes)
        if not ticks:
            return 0.0
        return sum(t["ltq"] for t in ticks) / len(ticks)

    def has_symbol(self, symbol: str) -> bool:
        return symbol in self._data
