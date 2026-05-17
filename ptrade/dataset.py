"""时间序列数据切分工具。"""

from __future__ import annotations

from typing import Optional

import pandas as pd


def filter_by_date(
    data: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """按日期闭区间过滤时间索引数据。"""

    filtered = data
    if start_date:
        start_ts = pd.Timestamp(start_date, tz="UTC")
        filtered = filtered[filtered.index >= start_ts]
    if end_date:
        end_ts = pd.Timestamp(end_date, tz="UTC")
        filtered = filtered[filtered.index <= end_ts]
    return filtered.copy()
