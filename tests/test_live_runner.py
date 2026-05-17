"""LiveRunner 对账优先状态机测试。"""

from __future__ import annotations

import tempfile
import unittest
import logging
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd

from ptrade.live.broker import BrokerPosition, OrderResult
from ptrade.live.live_runner import LiveRunner, LiveRunnerConfig, OkxOhlcvDataFeed, main
from ptrade.live.state_manager import PositionSide, StateManager


class FakeBroker:
    def __init__(self) -> None:
        self.config = type("Config", (), {"dry_run": False})()
        self.position = BrokerPosition("BTC/USDT", "FLAT", 0.0, 0.0)
        self.open_orders: list[dict[str, Any]] = []
        self.market_orders: list[dict[str, Any]] = []
        self.stop_orders: list[dict[str, Any]] = []
        self.cancelled_orders: list[str] = []
        self.cancelled_stop_orders: list[str] = []
        self.fail_stop_order = False

    def fetch_position(self) -> BrokerPosition:
        return self.position

    def fetch_open_orders(self) -> list[dict[str, Any]]:
        return self.open_orders

    def fetch_open_stop_orders(self) -> list[dict[str, Any]]:
        return []

    def cancel_stop_order(self, order_id: str):
        self.cancelled_stop_orders.append(order_id)
        return {"id": order_id, "status": "cancel_requested"}

    def place_market_order(self, side: str, amount: float, reduce_only: bool = False) -> OrderResult:
        order_id = f"market-{len(self.market_orders) + 1}"
        self.market_orders.append({"id": order_id, "side": side, "amount": amount})
        return OrderResult(order_id, "BTC/USDT", side, amount, None, self.market_orders[-1])

    def place_stop_market_order(
        self,
        side: str,
        amount: float,
        stop_price: float,
        reduce_only: bool = True,
    ) -> OrderResult:
        if self.fail_stop_order:
            raise RuntimeError("stop order failed")
        order_id = f"stop-{len(self.stop_orders) + 1}"
        raw = {"id": order_id, "side": side, "amount": amount, "stop_price": stop_price}
        self.stop_orders.append(raw)
        self.open_orders = [raw]
        return OrderResult(order_id, "BTC/USDT", side, amount, stop_price, raw)

    def replace_stop_market_order(
        self,
        old_order_id: str,
        side: str,
        amount: float,
        stop_price: float,
    ) -> OrderResult:
        self.cancelled_orders.append(old_order_id)
        return self.place_stop_market_order(side, amount, stop_price)


class FakeDataFeed:
    def __init__(self, data: pd.DataFrame) -> None:
        self.data = data

    def fetch_ohlcv_frame(self) -> pd.DataFrame:
        return self.data


class FakeStrategy:
    def __init__(self, signal_data: pd.DataFrame) -> None:
        self.signal_data = signal_data

    def add_indicators_and_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.signal_data


class LiveRunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.manager = StateManager(Path(self.tmp_dir.name) / "live_state.db")
        self.logger = logging.getLogger("test.live_runner")
        self.logger.handlers = [logging.NullHandler()]

    def tearDown(self) -> None:
        self.manager.close()
        self.tmp_dir.cleanup()

    def test_reconcile_marks_flat_when_exchange_position_is_flat(self) -> None:
        self.manager.open_position(
            symbol="BTC/USDT",
            side=PositionSide.LONG,
            position_size=0.1,
            entry_price=100.0,
            chandelier_stop=95.0,
            stop_order_id="stop-1",
            last_kline_ts=1,
        )
        runner = LiveRunner(
            LiveRunnerConfig(),
            self.manager,
            FakeBroker(),
            FakeDataFeed(self._signal_ready_frame(signal=0)),
            FakeStrategy(self._signal_ready_frame(signal=0)),
            self.logger,
        )

        with redirect_stdout(StringIO()):
            runner.reconcile()

        state = self.manager.get_state("BTC/USDT")
        trades = self.manager.list_trades("BTC/USDT")
        self.assertEqual(state.position_side, PositionSide.FLAT)
        self.assertEqual(len(trades), 1)

    def test_run_once_enters_position_and_places_stop(self) -> None:
        broker = FakeBroker()
        runner = LiveRunner(
            LiveRunnerConfig(ema_length=20),
            self.manager,
            broker,
            FakeDataFeed(pd.DataFrame()),
            FakeStrategy(self._signal_ready_frame(signal=1)),
            self.logger,
        )

        with redirect_stdout(StringIO()):
            result = runner.run_once()

        state = self.manager.get_state("BTC/USDT")
        self.assertEqual(result, "entered_position")
        self.assertEqual(state.position_side, PositionSide.LONG)
        self.assertEqual(state.stop_order_id, "stop-1")
        self.assertEqual(len(broker.market_orders), 1)
        self.assertEqual(len(broker.stop_orders), 1)

    def test_entry_state_is_persisted_if_stop_order_fails(self) -> None:
        broker = FakeBroker()
        broker.fail_stop_order = True
        runner = LiveRunner(
            LiveRunnerConfig(ema_length=20),
            self.manager,
            broker,
            FakeDataFeed(pd.DataFrame()),
            FakeStrategy(self._signal_ready_frame(signal=1)),
            self.logger,
        )

        with redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, "stop order failed"):
                runner.run_once()

        state = self.manager.get_state("BTC/USDT")
        trades = self.manager.list_trades("BTC/USDT")
        self.assertEqual(state.position_side, PositionSide.LONG)
        self.assertEqual(state.stop_order_id, "")
        self.assertEqual(len(trades), 1)

    def test_reconcile_rejects_exchange_position_when_local_flat(self) -> None:
        broker = FakeBroker()
        broker.position = BrokerPosition("BTC/USDT", "LONG", 0.1, 100.0)
        runner = LiveRunner(
            LiveRunnerConfig(),
            self.manager,
            broker,
            FakeDataFeed(pd.DataFrame()),
            FakeStrategy(self._signal_ready_frame(signal=0)),
            self.logger,
        )

        with redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, "交易所已有仓位"):
                runner.reconcile()

    def test_reconcile_can_adopt_exchange_position(self) -> None:
        broker = FakeBroker()
        broker.position = BrokerPosition("BTC/USDT", "LONG", 0.1, 100.0)
        runner = LiveRunner(
            LiveRunnerConfig(adopt_exchange_position=True),
            self.manager,
            broker,
            FakeDataFeed(pd.DataFrame()),
            FakeStrategy(self._signal_ready_frame(signal=0)),
            self.logger,
        )

        with redirect_stdout(StringIO()):
            runner.reconcile()

        state = self.manager.get_state("BTC/USDT")
        self.assertEqual(state.position_side, PositionSide.LONG)
        self.assertEqual(state.position_size, 0.1)
        self.assertEqual(state.stop_order_id, "")

    def test_cleanup_stale_stop_orders_keeps_local_stop(self) -> None:
        self.manager.open_position(
            symbol="BTC/USDT",
            side=PositionSide.LONG,
            position_size=0.1,
            entry_price=100.0,
            chandelier_stop=95.0,
            stop_order_id="keep-stop",
            last_kline_ts=1,
        )
        broker = FakeBroker()
        broker.position = BrokerPosition("BTC/USDT", "LONG", 0.1, 100.0)
        broker.fetch_open_stop_orders = lambda: [{"id": "keep-stop"}, {"id": "stale-stop"}]
        runner = LiveRunner(
            LiveRunnerConfig(cleanup_stale_stops=True),
            self.manager,
            broker,
            FakeDataFeed(pd.DataFrame()),
            FakeStrategy(self._signal_ready_frame(signal=0)),
            self.logger,
        )

        with redirect_stdout(StringIO()):
            runner.reconcile()

        self.assertEqual(broker.cancelled_stop_orders, ["stale-stop"])

    def test_force_signal_overrides_latest_signal(self) -> None:
        broker = FakeBroker()
        runner = LiveRunner(
            LiveRunnerConfig(ema_length=20, force_signal=1),
            self.manager,
            broker,
            FakeDataFeed(pd.DataFrame()),
            FakeStrategy(self._signal_ready_frame(signal=0)),
            self.logger,
        )

        with redirect_stdout(StringIO()):
            result = runner.run_once()

        state = self.manager.get_state("BTC/USDT")
        self.assertEqual(result, "entered_position")
        self.assertEqual(state.position_side, PositionSide.LONG)

    def test_force_process_ignores_processed_kline(self) -> None:
        data = self._signal_ready_frame(signal=1)
        latest_ts = int(data.index[-1].timestamp() * 1000)
        self.manager.mark_kline_processed("BTC/USDT", latest_ts)
        broker = FakeBroker()
        runner = LiveRunner(
            LiveRunnerConfig(ema_length=20, force_signal=1, force_process=True),
            self.manager,
            broker,
            FakeDataFeed(pd.DataFrame()),
            FakeStrategy(data),
            self.logger,
        )

        with redirect_stdout(StringIO()):
            result = runner.run_once()

        self.assertEqual(result, "entered_position")
        self.assertEqual(len(broker.market_orders), 1)

    def test_dry_run_reconcile_keeps_local_mock_position(self) -> None:
        self.manager.open_position(
            symbol="BTC/USDT",
            side=PositionSide.LONG,
            position_size=0.1,
            entry_price=100.0,
            chandelier_stop=95.0,
            stop_order_id="stop-1",
            last_kline_ts=1,
        )
        broker = FakeBroker()
        broker.config = type("Config", (), {"dry_run": True})()
        runner = LiveRunner(
            LiveRunnerConfig(),
            self.manager,
            broker,
            FakeDataFeed(pd.DataFrame()),
            FakeStrategy(self._signal_ready_frame(signal=0)),
            self.logger,
        )

        with redirect_stdout(StringIO()):
            runner.reconcile()

        state = self.manager.get_state("BTC/USDT")
        self.assertEqual(state.position_side, PositionSide.LONG)

    def test_run_once_skips_processed_kline(self) -> None:
        data = self._signal_ready_frame(signal=1)
        latest_ts = int(data.index[-1].timestamp() * 1000)
        self.manager.mark_kline_processed("BTC/USDT", latest_ts)
        broker = FakeBroker()
        runner = LiveRunner(
            LiveRunnerConfig(ema_length=20),
            self.manager,
            broker,
            FakeDataFeed(pd.DataFrame()),
            FakeStrategy(data),
            self.logger,
        )

        with redirect_stdout(StringIO()):
            result = runner.run_once()

        self.assertEqual(result, "skipped_already_processed")
        self.assertEqual(len(broker.market_orders), 0)

    def test_run_once_updates_stop_for_existing_long(self) -> None:
        self.manager.open_position(
            symbol="BTC/USDT",
            side=PositionSide.LONG,
            position_size=0.1,
            entry_price=100.0,
            chandelier_stop=95.0,
            stop_order_id="stop-old",
            last_kline_ts=1,
        )
        broker = FakeBroker()
        broker.position = BrokerPosition("BTC/USDT", "LONG", 0.1, 100.0)
        broker.open_orders = [{"id": "stop-old"}]
        runner = LiveRunner(
            LiveRunnerConfig(ema_length=20, chandelier_atr_multiplier=2.5),
            self.manager,
            broker,
            FakeDataFeed(pd.DataFrame()),
            FakeStrategy(self._signal_ready_frame(signal=0, last_high=120.0, last_low=118.0)),
            self.logger,
        )

        with redirect_stdout(StringIO()):
            result = runner.run_once()

        state = self.manager.get_state("BTC/USDT")
        self.assertEqual(result, "updated_stop_order")
        self.assertEqual(broker.cancelled_orders, ["stop-old"])
        self.assertGreater(state.chandelier_stop, 95.0)

    def test_ohlcv_feed_drops_unclosed_last_bar(self) -> None:
        broker = FakeBroker()
        broker.exchange = type("Exchange", (), {})()
        now = pd.Timestamp.now(tz="UTC")
        last_open = now.floor("4h")
        rows = []
        for idx in range(5):
            ts = int((last_open - pd.Timedelta(hours=4 * (4 - idx))).timestamp() * 1000)
            rows.append([ts, 100 + idx, 101 + idx, 99 + idx, 100 + idx, 1000])
        broker.exchange.fetch_ohlcv = lambda symbol, timeframe, limit: rows

        feed = OkxOhlcvDataFeed(broker, "BTC/USDT", warmup_bars=3)
        data = feed.fetch_ohlcv_frame()

        self.assertEqual(len(data), 3)
        self.assertLess(data.index[-1], last_open)

    def test_force_signal_without_demo_confirmation_exits(self) -> None:
        with patch("sys.argv", ["live_runner", "--force-signal", "1"]):
            with self.assertRaises(SystemExit):
                main()

    def test_demo_force_signal_confirmation_allows_argument_validation(self) -> None:
        with patch(
            "sys.argv",
            [
                "live_runner",
                "--demo",
                "--force-signal",
                "1",
                "--allow-demo-force-signal",
                "I_UNDERSTAND_DEMO_ORDER",
            ],
        ), patch("ptrade.live.live_runner.OkxBroker", side_effect=RuntimeError("stop after validation")):
            with self.assertRaisesRegex(RuntimeError, "stop after validation"):
                main()

    @staticmethod
    def _signal_ready_frame(signal: int, last_high: float = 110.0, last_low: float = 99.0) -> pd.DataFrame:
        index = pd.date_range("2024-01-01", periods=80, freq="4h", tz="UTC")
        close = pd.Series([100 + i * 0.2 for i in range(80)], index=index)
        data = pd.DataFrame(
            {
                "open": close,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 1000.0,
            },
            index=index,
        )
        data.iloc[-1, data.columns.get_loc("high")] = last_high
        data.iloc[-1, data.columns.get_loc("low")] = last_low

        signal_data = data.copy()
        signal_data["atr_14"] = 2.0
        signal_data["signal"] = 0
        signal_data.iloc[-1, signal_data.columns.get_loc("signal")] = signal
        return signal_data


if __name__ == "__main__":
    unittest.main()
