"""优化器模块的离线基础测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ptrade.optimizer import OptimizationJob, export_heatmap_html, optimize


class OptimizerTest(unittest.TestCase):
    def test_optimize_returns_expected_columns(self) -> None:
        index = pd.date_range("2024-01-01", periods=260, freq="4h", tz="UTC")
        close = pd.Series(range(100, 360), index=index, dtype=float)
        raw_data = pd.DataFrame(
            {
                "open": close,
                "high": close + 2,
                "low": close - 2,
                "close": close,
                "volume": 1000.0,
            },
            index=index,
        )
        jobs = [
            OptimizationJob(
                ema_length=50,
                adx_threshold=0.0,
                chandelier_atr_multiplier=2.5,
                risk_per_trade=0.015,
                max_position_fraction=1.0,
            )
        ]

        results = optimize(raw_data, jobs, processes=1)

        self.assertIn("sharpe_ratio", results.columns)
        self.assertIn("final_cash", results.columns)
        self.assertEqual(len(results), 1)

    def test_heatmap_exports_html(self) -> None:
        results = pd.DataFrame(
            [
                {
                    "ema_length": 50.0,
                    "adx_threshold": 15.0,
                    "chandelier_atr_multiplier": 2.0,
                    "final_cash": 11000.0,
                    "total_trades": 12.0,
                    "win_rate": 0.4,
                    "max_drawdown": -0.1,
                    "sharpe_ratio": 0.5,
                }
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "heatmap.html"
            export_heatmap_html(results, output_path)

            self.assertTrue(output_path.exists())
            self.assertIn("参数网格热力图", output_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
