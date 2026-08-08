"""
SMMA (Smoothed/Wilder Moving Average) and crossover detection.

SMMA formula:
    First value  = simple average of the first `period` closes
    Subsequent   = (prev_smma * (period - 1) + close) / period
"""

from typing import List, Optional


def compute_smma_series(closes: List[float], period: int) -> List[Optional[float]]:
    """Return an SMMA series aligned 1:1 with `closes` (None before warm-up)."""
    n = len(closes)
    out: List[Optional[float]] = [None] * n
    if n < period:
        return out

    seed = sum(closes[:period]) / period
    out[period - 1] = seed
    prev = seed
    for i in range(period, n):
        prev = (prev * (period - 1) + closes[i]) / period
        out[i] = prev
    return out


class CrossoverDetector:
    """
    Tracks the fast/slow SMMA relationship for one symbol and reports the
    instant a crossover happens (BUY = fast crosses above slow, SELL = fast
    crosses below slow). Feed it (fast, slow) pairs in time order.
    """

    def __init__(self):
        self._prev_relation: Optional[str] = None  # "above" | "below"

    def update(self, fast: Optional[float], slow: Optional[float]) -> Optional[str]:
        if fast is None or slow is None:
            return None

        relation = "above" if fast > slow else ("below" if fast < slow else self._prev_relation)
        signal = None
        if self._prev_relation is not None and relation != self._prev_relation:
            if relation == "above":
                signal = "BUY"
            elif relation == "below":
                signal = "SELL"
        self._prev_relation = relation
        return signal
