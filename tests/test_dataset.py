"""数据切分工具测试。"""

from __future__ import annotations

import unittest

import pandas as pd

from ptrade.dataset import filter_by_date


class DatasetTest(unittest.TestCase):
    def test_filter_by_date_uses_closed_interval(self) -> None:
        index = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
        data = pd.DataFrame({"close": range(5)}, index=index)

        filtered = filter_by_date(data, "2024-01-02", "2024-01-04")

        self.assertEqual(len(filtered), 3)
        self.assertEqual(filtered.index.min(), pd.Timestamp("2024-01-02", tz="UTC"))
        self.assertEqual(filtered.index.max(), pd.Timestamp("2024-01-04", tz="UTC"))


if __name__ == "__main__":
    unittest.main()
