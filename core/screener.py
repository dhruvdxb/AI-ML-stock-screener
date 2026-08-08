"""
Stock screening + liquidity filter (assignment sections 1 & 2).
"""

from typing import Dict, List

import config


def passes_screen(quote: dict) -> bool:
    ltp = quote.get("ltp", 0)
    bid_qty = quote.get("bid_qty", 0)
    ask_qty = quote.get("ask_qty", 0)

    if not (config.LTP_MIN <= ltp <= config.LTP_MAX):
        return False
    if bid_qty <= config.MIN_BID_QTY:
        return False
    if ask_qty <= config.MIN_ASK_QTY:
        return False
    return True


def screen_quotes(quotes: Dict[str, dict]) -> List[str]:
    """Return the list of symbols passing the LTP + liquidity filters."""
    return [sym for sym, q in quotes.items() if passes_screen(q)]
