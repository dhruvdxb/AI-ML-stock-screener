"""
AI/ML-Based Stock Market Screening and Analysis System
Entry point.

Usage:
    python main.py                     # demo mode with simulated data
    python main.py --broker mock       # same as above, explicit
    python main.py --broker fyers      # requires FYERS_CLIENT_ID / FYERS_ACCESS_TOKEN
    python main.py --broker angelone   # requires ANGEL_* env vars
"""

import argparse
import sys

import config
from brokers import get_broker
from gui.dashboard import run_dashboard


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--broker", default=config.BROKER, choices=["mock", "fyers", "angelone"],
        help="Which broker/data source to use (default: %(default)s)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    broker = get_broker(args.broker)
    print(f"Starting AI/ML Stock Screener with broker='{broker.name}' ...")
    try:
        run_dashboard(broker)
    except RuntimeError as e:
        print(f"\nERROR: {e}\n", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
