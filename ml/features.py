"""
Feature engineering for each SMMA crossover event.

Core hypothesis from the assignment: profitable trades are often preceded
by a sudden increase in LTQ (Last Traded Quantity) in the direction of the
trade. We encode that plus a handful of complementary quantitative features.
"""

from typing import Dict, Optional

import config
from core.market_data_store import MarketDataStore

FEATURE_NAMES = [
    "ltq_ratio_2v5",        # avg LTQ(2min) / avg LTQ(5min) -- sudden burst detector
    "etq_5min",
    "etq_20min",
    "etq_60min",
    "price_momentum_20min", # (ltp - avg_price_20min) / avg_price_20min
    "price_momentum_60min",
    "smma_gap_pct",         # (smma_fast - smma_slow) / smma_slow
    "bid_ask_imbalance",    # (bid_qty - ask_qty) / (bid_qty + ask_qty)
    "signal_direction_num", # +1 for BUY signal, -1 for SELL signal
    # NOTE: named distinctly from the trade log's own "direction" column
    # (which stores "BUY"/"SELL" text) to avoid a duplicate-column collision
    # when features are appended alongside it in data/trade_log.csv.
]


def extract_features(symbol: str, signal: str, quote: dict, store: MarketDataStore) -> Optional[Dict[str, float]]:
    """Build the feature vector for a just-fired crossover signal.
    Returns None if there isn't enough history yet to compute it safely."""

    ltq_short = store.get_avg_ltq(symbol, config.LTQ_SHORT_WINDOW_MIN)
    ltq_long = store.get_avg_ltq(symbol, config.LTQ_LONG_WINDOW_MIN)
    ltq_ratio = (ltq_short / ltq_long) if ltq_long > 0 else 1.0

    etq5 = store.get_etq(symbol, 5)
    etq20 = store.get_etq(symbol, 20)
    etq60 = store.get_etq(symbol, 60)

    avg20 = store.get_avg_price(symbol, 20)
    avg60 = store.get_avg_price(symbol, 60)
    ltp = quote["ltp"]
    if avg20 is None or avg60 is None or avg20 == 0 or avg60 == 0:
        return None

    fast, slow = store.get_smma(symbol)
    if fast is None or slow is None or slow == 0:
        return None

    bid_qty = quote.get("bid_qty", 0)
    ask_qty = quote.get("ask_qty", 0)
    denom = bid_qty + ask_qty
    imbalance = (bid_qty - ask_qty) / denom if denom > 0 else 0.0

    return {
        "ltq_ratio_2v5": ltq_ratio,
        "etq_5min": etq5,
        "etq_20min": etq20,
        "etq_60min": etq60,
        "price_momentum_20min": (ltp - avg20) / avg20,
        "price_momentum_60min": (ltp - avg60) / avg60,
        "smma_gap_pct": (fast - slow) / slow,
        "bid_ask_imbalance": imbalance,
        "signal_direction_num": 1.0 if signal == "BUY" else -1.0,
    }
