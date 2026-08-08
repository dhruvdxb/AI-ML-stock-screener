"""
Live tabular dashboard (assignment section 7) tying every other module
together: screening, SMMA/crossover detection, ETQ/avg-price windows,
market depth, and the AI/ML accept/avoid analysis.
"""

import sys
import time
from typing import Dict

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QTableWidget, QTableWidgetItem, QWidget,
    QVBoxLayout, QHBoxLayout, QLabel, QHeaderView, QStatusBar,
)

import config
from core.market_data_store import MarketDataStore
from core.screener import screen_quotes
from ml.features import extract_features
from ml.model import CrossoverPredictor
from ml.trade_logger import TradeLogger

COLUMNS = [
    "Symbol", "LTP", "SMMA20", "SMMA120", "Signal",
    "ETQ 5m", "ETQ 20m", "ETQ 60m", "AvgLTP 20m", "AvgLTP 60m",
    "Bid Price", "Bid Qty", "Ask Price", "Ask Qty",
    "AI Decision", "Confidence", "Why",
]


class QuotePoller(QThread):
    """Background thread that polls the broker on a fixed interval so the
    Qt event loop / GUI never blocks on network I/O."""
    quotes_ready = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, broker, symbols, interval_sec):
        super().__init__()
        self.broker = broker
        self.symbols = symbols
        self.interval_sec = interval_sec
        self._running = True

    def run(self):
        while self._running:
            try:
                quotes = self.broker.get_quotes(self.symbols)
                self.quotes_ready.emit(quotes)
            except Exception as e:
                self.error.emit(str(e))
            self.sleep(self.interval_sec)

    def stop(self):
        self._running = False


class DashboardWindow(QMainWindow):
    def __init__(self, broker):
        super().__init__()
        self.broker = broker
        self.store = MarketDataStore()
        self.predictor = CrossoverPredictor()
        self.trade_logger = TradeLogger()
        # last known AI decision per symbol, persisted until the next signal
        self._last_ai: Dict[str, dict] = {}

        self.setWindowTitle("AI/ML Stock Screener - SSG Infotech Assignment")
        self.resize(1500, 700)
        self._build_ui()

        self.symbols = config.get_universe()
        self.poller = QuotePoller(self.broker, self.symbols, config.REFRESH_INTERVAL_SEC)
        self.poller.quotes_ready.connect(self.on_quotes)
        self.poller.error.connect(self.on_error)
        self.poller.start()

        self._retrain_check_timer = QTimer(self)
        self._retrain_check_timer.timeout.connect(self.predictor.refresh)
        self._retrain_check_timer.start(60_000)  # pick up a freshly trained model every minute

    # ------------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        layout = QVBoxLayout(central)

        header = QHBoxLayout()
        self.title_label = QLabel(
            f"Broker: {self.broker.name}  |  Universe filters: "
            f"LTP {config.LTP_MIN}-{config.LTP_MAX}, "
            f"Bid/Ask Qty > {config.MIN_BID_QTY:,}"
        )
        self.status_label = QLabel("Starting...")
        header.addWidget(self.title_label)
        header.addStretch()
        header.addWidget(self.status_label)
        layout.addLayout(header)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSortingEnabled(True)
        layout.addWidget(self.table)

        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())

    # ------------------------------------------------------------------
    def on_error(self, message: str):
        self.statusBar().showMessage(f"Broker error: {message}", 8000)

    def on_quotes(self, quotes: Dict[str, dict]):
        if not quotes:
            return

        # 1. Feed every quote into the store (bars/SMMA/ETQ update for all
        #    scanned symbols, not just the ones currently passing the filter,
        #    since a stock can enter/leave the filter tick to tick).
        for symbol, quote in quotes.items():
            signal = self.store.add_tick(quote)
            if signal:
                self._handle_signal(symbol, signal, quote)

        # 2. Apply the screen (LTP range + liquidity) for what to *display*.
        screened_symbols = screen_quotes(quotes)
        self._render_table(screened_symbols, quotes)

        self.status_label.setText(
            f"{len(screened_symbols)}/{len(quotes)} stocks pass screen  |  "
            f"Updated {time.strftime('%H:%M:%S')}  |  "
            f"Model: {'trained' if self.predictor.using_trained_model else 'rule-based (cold start)'}"
        )

    def _handle_signal(self, symbol: str, signal: str, quote: dict):
        features = extract_features(symbol, signal, quote, self.store)
        closed = self.trade_logger.on_signal(symbol, signal, quote["ltp"], features)
        if closed:
            outcome = "PROFIT" if closed["pnl"] > 0 else "LOSS"
            self.statusBar().showMessage(
                f"{symbol}: {closed['direction']} trade closed -> {outcome} "
                f"({closed['pnl']:+.2f})", 6000
            )

        if features is not None:
            proba, decision, explanation = self.predictor.predict(features)
            self._last_ai[symbol] = {
                "decision": decision,
                "confidence": proba,
                "explanation": explanation,
                "signal": signal,
            }

    # ------------------------------------------------------------------
    def _render_table(self, symbols, quotes: Dict[str, dict]):
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(symbols))

        for row, symbol in enumerate(symbols):
            q = quotes[symbol]
            fast, slow = self.store.get_smma(symbol)
            signal = self.store.get_last_signal(symbol) or "-"
            etq5 = self.store.get_etq(symbol, 5)
            etq20 = self.store.get_etq(symbol, 20)
            etq60 = self.store.get_etq(symbol, 60)
            avg20 = self.store.get_avg_price(symbol, 20)
            avg60 = self.store.get_avg_price(symbol, 60)
            ai = self._last_ai.get(symbol)

            values = [
                symbol,
                f'{q["ltp"]:.2f}',
                f"{fast:.2f}" if fast is not None else "-",
                f"{slow:.2f}" if slow is not None else "-",
                signal,
                f"{etq5:,}",
                f"{etq20:,}",
                f"{etq60:,}",
                f"{avg20:.2f}" if avg20 is not None else "-",
                f"{avg60:.2f}" if avg60 is not None else "-",
                f'{q["bid_price"]:.2f}',
                f'{q["bid_qty"]:,}',
                f'{q["ask_price"]:.2f}',
                f'{q["ask_qty"]:,}',
                ai["decision"] if ai else "-",
                f'{ai["confidence"]*100:.0f}%' if ai else "-",
                ai["explanation"] if ai else "",
            ]

            for col, val in enumerate(values):
                item = QTableWidgetItem(val)
                if col in (1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row, col, item)

            self._colorize_row(row, signal, ai)

        self.table.setSortingEnabled(True)

    def _colorize_row(self, row: int, signal: str, ai: dict):
        color = None
        if ai:
            if ai["decision"] == "ACCEPT" and ai["signal"] == "BUY":
                color = QColor(200, 255, 200)   # light green
            elif ai["decision"] == "ACCEPT" and ai["signal"] == "SELL":
                color = QColor(255, 220, 200)   # light orange
            elif ai["decision"] == "AVOID":
                color = QColor(255, 210, 210)   # light red
        if color:
            for col in range(self.table.columnCount()):
                item = self.table.item(row, col)
                if item:
                    item.setBackground(color)

    def closeEvent(self, event):
        self.poller.stop()
        self.poller.wait(2000)
        super().closeEvent(event)


def run_dashboard(broker):
    broker.connect()
    app = QApplication(sys.argv)
    win = DashboardWindow(broker)
    win.show()
    sys.exit(app.exec_())
