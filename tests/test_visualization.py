"""可视化模块的离线基础测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ptrade.visualization import BacktestChart


class BacktestChartTest(unittest.TestCase):
    def test_chart_exports_html(self) -> None:
        index = pd.date_range("2024-01-01", periods=5, freq="4h", tz="UTC")
        data = pd.DataFrame(
            {
                "open": [100, 101, 102, 103, 104],
                "high": [102, 103, 104, 105, 106],
                "low": [99, 100, 101, 102, 103],
                "close": [101, 102, 103, 104, 105],
                "bb_lower": [95, 96, 97, 98, 99],
                "bb_mid": [100, 101, 102, 103, 104],
                "bb_upper": [105, 106, 107, 108, 109],
                "kc_lower": [94, 95, 96, 97, 98],
                "kc_upper": [106, 107, 108, 109, 110],
                "ema_200": [98, 99, 100, 101, 102],
            },
            index=index,
        )
        trades = pd.DataFrame(
            [
                {
                    "entry_time": index[1],
                    "exit_time": index[3],
                    "direction": 1,
                    "entry_price": 102.0,
                    "exit_price": 104.0,
                    "pnl": 20.0,
                    "exit_reason": "take_profit_mid_band",
                }
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "chart.html"
            BacktestChart().export(data, trades, output_path, bars=5)

            self.assertTrue(output_path.exists())
            self.assertIn("BB-KC Squeeze", output_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
