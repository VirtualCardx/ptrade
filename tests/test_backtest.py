"""BacktestSimulator 的离线基础测试。"""

from __future__ import annotations

import unittest

import pandas as pd

from ptrade.backtest import BacktestConfig, BacktestSimulator, ExitLogic
from ptrade.main import parse_exit_logic


class BacktestSimulatorTest(unittest.TestCase):
    def test_long_position_can_exit_by_mid_band(self) -> None:
        index = pd.date_range("2024-01-01", periods=3, freq="4h", tz="UTC")
        data = pd.DataFrame(
            {
                "open": [100.0, 105.0, 106.0],
                "high": [101.0, 107.0, 108.0],
                "low": [99.0, 103.0, 99.0],
                "close": [100.0, 106.0, 101.0],
                "bb_mid": [95.0, 100.0, 100.0],
                "atr_14": [2.0, 2.0, 2.0],
                "signal": [1, 0, 0],
            },
            index=index,
        )
        simulator = BacktestSimulator(BacktestConfig(fee_rate=0.0, slippage_rate=0.0))

        _, metrics = simulator.run(data)

        self.assertEqual(metrics["total_trades"], 1.0)
        self.assertEqual(simulator.trades[0].exit_reason, "take_profit_mid_band")
        self.assertGreater(metrics["final_cash"], 0.0)

    def test_stop_loss_has_priority_over_mid_band(self) -> None:
        index = pd.date_range("2024-01-01", periods=2, freq="4h", tz="UTC")
        data = pd.DataFrame(
            {
                "open": [100.0, 98.0],
                "high": [101.0, 101.0],
                "low": [99.0, 95.0],
                "close": [100.0, 99.0],
                "bb_mid": [96.0, 99.0],
                "atr_14": [2.0, 2.0],
                "signal": [1, 0],
            },
            index=index,
        )
        simulator = BacktestSimulator(BacktestConfig(fee_rate=0.0, slippage_rate=0.0))

        simulator.run(data)

        self.assertEqual(simulator.trades[0].exit_reason, "stop_loss")

    def test_position_size_uses_fixed_risk_budget(self) -> None:
        simulator = BacktestSimulator(
            BacktestConfig(
                initial_cash=10_000.0,
                fee_rate=0.0,
                slippage_rate=0.0,
                risk_per_trade=0.02,
                max_position_fraction=1.0,
            )
        )

        quantity = simulator._calculate_quantity(
            equity=10_000.0,
            entry_price=100.0,
            stop_distance=20.0,
        )

        self.assertEqual(quantity, 10.0)

    def test_fixed_r_exit_takes_profit_at_target(self) -> None:
        index = pd.date_range("2024-01-01", periods=2, freq="4h", tz="UTC")
        data = pd.DataFrame(
            {
                "open": [100.0, 110.0],
                "high": [101.0, 113.0],
                "low": [99.0, 109.0],
                "close": [100.0, 112.0],
                "bb_mid": [95.0, 95.0],
                "atr_14": [2.0, 2.0],
                "signal": [1, 0],
            },
            index=index,
        )
        simulator = BacktestSimulator(
            BacktestConfig(fee_rate=0.0, slippage_rate=0.0, exit_logic=ExitLogic.FIXED_R)
        )

        simulator.run(data)

        self.assertEqual(simulator.trades[0].exit_reason, "take_profit_fixed_r")
        self.assertEqual(simulator.trades[0].exit_price, 112.0)

    def test_chandelier_stop_updates_after_bar_and_exits_next_bar(self) -> None:
        index = pd.date_range("2024-01-01", periods=3, freq="4h", tz="UTC")
        data = pd.DataFrame(
            {
                "open": [100.0, 108.0, 106.0],
                "high": [101.0, 110.0, 107.0],
                "low": [99.0, 107.0, 104.0],
                "close": [100.0, 109.0, 105.0],
                "bb_mid": [95.0, 95.0, 95.0],
                "atr_14": [2.0, 2.0, 2.0],
                "signal": [1, 0, 0],
            },
            index=index,
        )
        simulator = BacktestSimulator(
            BacktestConfig(
                fee_rate=0.0,
                slippage_rate=0.0,
                exit_logic=ExitLogic.CHANDELIER,
                chandelier_atr_multiplier=2.5,
            )
        )

        simulator.run(data)

        self.assertEqual(simulator.trades[0].exit_reason, "chandelier_stop")
        self.assertEqual(simulator.trades[0].exit_time, index[2])
        self.assertEqual(simulator.trades[0].exit_price, 105.0)

    def test_parse_exit_logic_variants(self) -> None:
        self.assertEqual(parse_exit_logic("3R")[0], ExitLogic.FIXED_R)
        self.assertEqual(parse_exit_logic("chandelier_2.5")[0], ExitLogic.CHANDELIER)
        self.assertEqual(parse_exit_logic("chandelier_2.5")[2], 2.5)


if __name__ == "__main__":
    unittest.main()
