"""SQLite StateManager 测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ptrade.live.state_manager import (
    PositionSide,
    StateManager,
    TradeAction,
    TradeJournalEntry,
)


class StateManagerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "live_state.db"
        self.manager = StateManager(self.db_path)

    def tearDown(self) -> None:
        try:
            self.manager.close()
        except Exception:
            pass
        self.tmp_dir.cleanup()

    def test_default_state_is_flat(self) -> None:
        state = self.manager.get_state("BTC/USDT")

        self.assertEqual(state.position_side, PositionSide.FLAT)
        self.assertEqual(state.position_size, 0.0)

    def test_open_position_persists_after_restart(self) -> None:
        self.manager.open_position(
            symbol="BTC/USDT",
            side=PositionSide.LONG,
            position_size=0.12,
            entry_price=100000.0,
            chandelier_stop=95000.0,
            stop_order_id="stop-1",
            last_kline_ts=1710000000000,
        )
        self.manager.close()

        restarted = StateManager(self.db_path)
        try:
            state = restarted.get_state("BTC/USDT")
            self.assertEqual(state.position_side, PositionSide.LONG)
            self.assertEqual(state.extreme_price, 100000.0)
            self.assertEqual(state.chandelier_stop, 95000.0)
            self.assertEqual(state.stop_order_id, "stop-1")
        finally:
            restarted.close()

    def test_update_chandelier_state_keeps_extreme_price(self) -> None:
        self.manager.open_position(
            symbol="BTC/USDT",
            side=PositionSide.LONG,
            position_size=0.1,
            entry_price=100.0,
            chandelier_stop=95.0,
            stop_order_id="stop-1",
            last_kline_ts=1,
        )

        state = self.manager.update_chandelier_state(
            symbol="BTC/USDT",
            latest_high=110.0,
            latest_low=98.0,
            chandelier_stop=105.0,
            stop_order_id="stop-2",
            last_kline_ts=2,
        )

        self.assertEqual(state.extreme_price, 110.0)
        self.assertEqual(state.chandelier_stop, 105.0)
        self.assertEqual(state.stop_order_id, "stop-2")
        self.assertEqual(state.last_kline_ts, 2)

    def test_kline_idempotency(self) -> None:
        self.manager.mark_kline_processed("BTC/USDT", 100)

        self.assertTrue(self.manager.has_processed_kline("BTC/USDT", 100))
        self.assertTrue(self.manager.has_processed_kline("BTC/USDT", 99))
        self.assertFalse(self.manager.has_processed_kline("BTC/USDT", 101))

    def test_trade_journal_round_trip(self) -> None:
        self.manager.record_trade(
            TradeJournalEntry(
                order_id="abc123",
                symbol="BTC/USDT",
                action=TradeAction.ENTRY,
                fill_price=100.5,
                position_size=0.1,
                timestamp=123456,
                note="demo fill",
            )
        )

        trades = self.manager.list_trades("BTC/USDT")

        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0].order_id, "abc123")
        self.assertEqual(trades[0].action, TradeAction.ENTRY)


if __name__ == "__main__":
    unittest.main()
