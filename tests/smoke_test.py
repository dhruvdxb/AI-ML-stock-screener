"""
Headless end-to-end smoke test: mock broker -> screener -> SMMA/crossover
-> ETQ/avg-price -> ML feature extraction -> trade logger -> predictor.

Does NOT require PyQt5 or a display, so it's a fast way to sanity-check the
core logic (and to see it actually work) before wiring up the GUI or a real
broker. Run with:

    python -m tests.smoke_test
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from brokers.mock_broker import MockBroker
from core.market_data_store import MarketDataStore
from core.screener import screen_quotes
from ml.features import extract_features
from ml.model import CrossoverPredictor
from ml.trade_logger import TradeLogger

SIMULATED_MINUTES = 900


def main():
    # Use a scratch trade log so repeated test runs don't pollute real data.
    config.TRADE_LOG_PATH = os.path.join(
        os.path.dirname(__file__), "_smoke_trade_log.csv")
    if os.path.exists(config.TRADE_LOG_PATH):
        os.remove(config.TRADE_LOG_PATH)

    broker = MockBroker()
    broker.connect()
    symbols = config.get_universe()

    store = MarketDataStore()
    predictor = CrossoverPredictor()
    logger = TradeLogger()

    signals_seen = 0
    trades_closed = 0
    profitable = 0
    screened_counts = []
    start_ts = 1_700_000_000  # arbitrary fixed epoch, minute-aligned

    for minute in range(SIMULATED_MINUTES):
        quotes = broker.get_quotes(symbols)
        sim_ts = start_ts + minute * config.BAR_INTERVAL_SECONDS
        for q in quotes.values():
            q["timestamp"] = sim_ts  # accelerated clock instead of wall time

        screened = screen_quotes(quotes)
        screened_counts.append(len(screened))

        for symbol, quote in quotes.items():
            signal = store.add_tick(quote)
            if not signal:
                continue
            signals_seen += 1
            features = extract_features(symbol, signal, quote, store)
            closed = logger.on_signal(symbol, signal, quote["ltp"], features)
            if closed:
                trades_closed += 1
                if closed["pnl"] > 0:
                    profitable += 1
            if features is not None:
                proba, decision, explanation = predictor.predict(features)
                if minute > SIMULATED_MINUTES - 5:  # print a sample near the end
                    print(f"[{symbol}] {signal} signal -> {decision} "
                          f"(confidence {proba*100:.0f}%): {explanation}")

    print("\n--- Smoke test summary ---")
    print(f"Universe size: {len(symbols)}")
    print(f"Avg stocks passing screen per tick: "
          f"{sum(screened_counts)/len(screened_counts):.1f} / {len(symbols)}")
    print(f"Crossover signals detected: {signals_seen}")
    print(f"Trades closed: {trades_closed} "
          f"(profitable: {profitable}, loss: {trades_closed - profitable})")
    print(f"Trade log written to: {config.TRADE_LOG_PATH}")

    assert signals_seen > 0, "No crossovers detected -- check indicator logic"
    assert trades_closed > 0, "No trades closed -- check trade logger"
    assert any(c > 0 for c in screened_counts), "Screener never passed a single stock"
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
