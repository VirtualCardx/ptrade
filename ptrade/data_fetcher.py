"""数据获取与清洗模块。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import ccxt
import pandas as pd


MS_PER_4H_BAR = 4 * 60 * 60 * 1000


@dataclass(frozen=True)
class FetchConfig:
    """数据获取参数。"""

    symbol: str = "BTC/USDT"
    timeframe: str = "4h"
    since: Optional[str] = "2018-01-01"
    limit_per_request: int = 100
    max_bars: int = 20000
    use_cache: bool = True
    cache_dir: Path = Path("data")


class DataFetcher:
    """负责数据获取与清洗。"""

    def __init__(self, config: FetchConfig) -> None:
        self.config = config
        self.exchange = ccxt.okx({"enableRateLimit": True})

    def fetch_ohlcv(self) -> pd.DataFrame:
        """优先读取本地缓存；没有缓存时从 OKX 拉取公开 K 线。"""

        cache_path = self._cache_path()
        if self.config.use_cache and cache_path.exists():
            return self._read_cache(cache_path)

        data = self._fetch_from_exchange()
        if self.config.use_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            data.to_csv(cache_path, index_label="timestamp")
        return data

    def _fetch_from_exchange(self) -> pd.DataFrame:
        """从 OKX 拉取 OHLCV，并返回标准 DataFrame。"""

        since_ms = None
        if self.config.since:
            since_ms = int(pd.Timestamp(self.config.since, tz="UTC").timestamp() * 1000)

        all_rows: list[list[float]] = []
        previous_since_ms = since_ms
        while len(all_rows) < self.config.max_bars:
            rows = self.exchange.fetch_ohlcv(
                symbol=self.config.symbol,
                timeframe=self.config.timeframe,
                since=since_ms,
                limit=self.config.limit_per_request,
            )
            if not rows:
                break

            all_rows.extend(rows)
            last_ts = rows[-1][0]
            since_ms = last_ts + 1

            # 只要交易所返回的最后时间戳还在前进，就继续分页。
            # 从很早的 since 开始时，OKX 可能单次只返回少量 K 线，不能用 len(rows) < limit 判断结束。
            if previous_since_ms is not None and since_ms <= previous_since_ms:
                break
            previous_since_ms = since_ms

            if pd.Timestamp(last_ts, unit="ms", tz="UTC") >= pd.Timestamp.utcnow().floor("h"):
                break

        if not all_rows:
            raise RuntimeError("未能获取到任何 K 线数据，请检查网络或交易所接口状态。")

        data = pd.DataFrame(
            all_rows[: self.config.max_bars],
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        data["timestamp"] = pd.to_datetime(data["timestamp"], unit="ms", utc=True)
        return self._clean(data)

    def _read_cache(self, cache_path: Path) -> pd.DataFrame:
        """读取本地 CSV 缓存，并复用统一清洗流程。"""

        data = pd.read_csv(cache_path)
        data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
        return self._clean(data)

    @staticmethod
    def _clean(data: pd.DataFrame) -> pd.DataFrame:
        """统一清洗：排序、去重、类型转换和缺失值处理。"""

        required_columns = ["timestamp", "open", "high", "low", "close", "volume"]
        missing = [column for column in required_columns if column not in data.columns]
        if missing:
            raise ValueError(f"K 线数据缺少必要字段：{missing}")

        cleaned = data[required_columns].copy()
        cleaned = cleaned.drop_duplicates("timestamp").sort_values("timestamp").set_index("timestamp")
        numeric_cols = ["open", "high", "low", "close", "volume"]
        cleaned[numeric_cols] = cleaned[numeric_cols].apply(pd.to_numeric, errors="coerce")
        return cleaned.dropna(subset=numeric_cols)

    def _cache_path(self) -> Path:
        """根据标的、周期和起始时间生成稳定缓存路径。"""

        symbol = self.config.symbol.replace("/", "_").replace(":", "_")
        since = self.config.since or "latest"
        filename = f"{symbol}_{self.config.timeframe}_{since}_{self.config.max_bars}.csv"
        return self.config.cache_dir / filename
