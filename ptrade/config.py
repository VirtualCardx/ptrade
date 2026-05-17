"""项目级配置对象。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ptrade.backtest import BacktestConfig
from ptrade.data_fetcher import FetchConfig
from ptrade.strategy import StrategyConfig


@dataclass(frozen=True)
class AppConfig:
    """主控脚本配置，聚合数据、策略、回测和输出参数。"""

    fetch: FetchConfig
    strategy: StrategyConfig
    backtest: BacktestConfig
    output_dir: Path = Path("output")
    chart: bool = False
    chart_bars: int = 1200
    start_date: Optional[str] = None
    end_date: Optional[str] = None

    @classmethod
    def default(cls) -> "AppConfig":
        return cls(
            fetch=FetchConfig(),
            strategy=StrategyConfig(),
            backtest=BacktestConfig(),
        )
