"""Walk-Forward Analysis 基础测试。"""

from __future__ import annotations

import unittest

import pandas as pd

from ptrade.walk_forward import calculate_wfa_summary, generate_rolling_folds, select_candidates


class WalkForwardTest(unittest.TestCase):
    def test_generate_rolling_folds(self) -> None:
        folds = generate_rolling_folds(
            start_date="2018-01-01",
            end_date="2020-12-31",
            train_months=24,
            test_months=6,
            step_months=6,
        )

        self.assertEqual(len(folds), 2)
        self.assertEqual(folds[0].train_start, pd.Timestamp("2018-01-01", tz="UTC"))
        self.assertEqual(folds[0].test_start, pd.Timestamp("2020-01-01", tz="UTC"))
        self.assertEqual(folds[1].train_start, pd.Timestamp("2018-07-01", tz="UTC"))

    def test_reject_overlapping_oos_windows(self) -> None:
        with self.assertRaises(ValueError):
            generate_rolling_folds(
                start_date="2018-01-01",
                end_date="2022-12-31",
                train_months=24,
                test_months=12,
                step_months=6,
            )

    def test_calculate_wfa_summary(self) -> None:
        index = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
        equity_curve = pd.DataFrame({"equity": [10000.0, 11000.0, 10500.0]}, index=index)
        fold_frame = pd.DataFrame({"test_trades": [2, 3]})

        summary = calculate_wfa_summary(equity_curve, 10000.0, fold_frame)

        self.assertEqual(summary["final_cash"], 10500.0)
        self.assertEqual(summary["total_oos_trades"], 5.0)
        self.assertLess(summary["max_drawdown"], 0.0)
        self.assertIn("sharpe_ratio", summary)

    def test_select_candidates_applies_parameter_guards(self) -> None:
        train_results = pd.DataFrame(
            [
                {"total_trades": 30, "adx_threshold": 0.0, "ema_length": 200, "sharpe_ratio": 2.0},
                {"total_trades": 30, "adx_threshold": 15.0, "ema_length": 50, "sharpe_ratio": 1.0},
                {"total_trades": 5, "adx_threshold": 20.0, "ema_length": 50, "sharpe_ratio": 3.0},
            ]
        )

        selected = select_candidates(
            train_results=train_results,
            min_train_trades=20,
            min_adx_threshold=15.0,
            max_ema_length=200,
        )

        self.assertEqual(len(selected), 1)
        self.assertEqual(float(selected.iloc[0]["adx_threshold"]), 15.0)


if __name__ == "__main__":
    unittest.main()
