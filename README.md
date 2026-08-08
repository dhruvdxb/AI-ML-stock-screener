# AI/ML-Based Stock Market Screening and Analysis System

A real-time NSE screener + live dashboard + ML-driven SMMA-crossover
accept/avoid analyzer, built to the assignment spec.

## Before you start: two things worth knowing

1. **Never submit real credentials.** All broker keys, tokens, PINs, and
   TOTP secrets are read from environment variables (see below), never
   hardcoded in the source. Double-check your `.env`/shell history isn't
   captured in your screen recording or zipped into the submission.
2. **Demo mode needs no broker account at all.** `--broker mock` (the
   default) simulates realistic tick data so you can develop, test, and
   even record your walkthrough without touching your real trading
   account. Swap to `fyers`/`angelone` only once you're ready to show it
   against live data.

## What's implemented

| Spec section | Where |
|---|---|
| 1. Stock screening (LTP 30-500) | `core/screener.py` |
| 2. Liquidity filter (bid/ask qty > 10L) | `core/screener.py` |
| 3. SMMA(20)/SMMA(120) | `core/indicators.py`, `core/market_data_store.py` |
| 4. ETQ (5/20/60 min) | `core/market_data_store.py` |
| 5. Avg LTP (20/60 min) | `core/market_data_store.py` |
| 6. Market depth | broker adapters in `brokers/` |
| 7. Live dashboard | `gui/dashboard.py` |
| SMMA crossover detection | `core/indicators.py::CrossoverDetector` |
| Trading logic / P&L | `ml/trade_logger.py` |
| ML accept/avoid + confidence + explanation | `ml/features.py`, `ml/model.py` |

**On the ML cold-start problem:** a classifier needs labeled trades to
train on, and you won't have any on minute one. `ml/model.py` uses a
transparent, documented rule-based scorer (weighted on LTQ burst,
order-book imbalance, price momentum, and SMMA separation strength) until
`data/trade_log.csv` has `config.MIN_TRAINING_SAMPLES` (default 30) closed
trades, at which point running `python -m ml.train_model` fits a
RandomForestClassifier and the dashboard picks it up automatically within
a minute. This is a legitimate, explainable answer to "how did you handle
having no historical data" if asked about it in the technical interview.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run in demo mode (no broker account needed)

```bash
python main.py --broker mock
```

## Run against a live broker

**Fyers**
```bash
python auth_helpers/fyers_login.py     # one-time, prints env vars to export
export FYERS_CLIENT_ID="..."
export FYERS_ACCESS_TOKEN="..."
python main.py --broker fyers
```

**Angel One**
```bash
export ANGEL_API_KEY="..."
export ANGEL_CLIENT_CODE="..."
export ANGEL_PIN="..."
export ANGEL_TOTP_SECRET="..."
# Also build an instrument token map (symbol,token CSV) -- Angel One's
# quote API needs numeric tokens, not trading symbols. Download their
# instrument master JSON (see SmartAPI docs) once and derive the CSV, then:
export ANGEL_INSTRUMENT_MAP="/path/to/angel_tokens.csv"
python main.py --broker angelone
```

> Broker SDK field names change over time -- if a live call errors out,
> check the field names in `brokers/fyers_broker.py` /
> `brokers/angelone_broker.py` against the current docs (linked in each
> file's docstring) and adjust the `.get(...)` lookups.

## Testing without a display or broker

```bash
python -m tests.smoke_test
```

Runs the full screener -> SMMA -> ETQ -> ML pipeline against the mock
broker on an accelerated clock, headless (no PyQt window), and asserts
crossovers are detected and trades get closed out. Good to run before you
touch the GUI or a live account.

## Training the ML model

```bash
python -m ml.train_model
```

Reads `data/trade_log.csv` (written automatically as the dashboard runs
and crossovers resolve), fits a RandomForestClassifier, prints held-out
accuracy/ROC-AUC and feature importances, and saves `data/model.pkl`. The
running dashboard checks for a new model file every 60 seconds.

## Building the .exe (Windows)

```bash
pyinstaller --noconfirm --onefile --windowed ^
    --name AIStockScreener ^
    --add-data "data;data" ^
    main.py
```

The built executable will be in `dist/AIStockScreener.exe`. (Run this on
Windows -- PyInstaller builds for the OS it runs on.)

## Deliverables checklist (per the assignment email)

- [ ] Python source code (this folder)
- [ ] `AIStockScreener.exe` (from the PyInstaller step above)
- [ ] Screen recording: program launch, live screening in action, the
      dashboard updating, and at least one SMMA crossover with the AI
      accept/avoid explanation showing
- [ ] Confirm no API keys/tokens/passwords appear anywhere in the code,
      the `.exe`, or the recording before you submit
