"""BB-KC Squeeze 策略信号模块。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pandas_ta as ta


@dataclass(frozen=True)
class StrategyConfig:
    """策略指标参数。"""

    bb_length: int = 20
    bb_std: float = 2.0
    kc_length: int = 20
    kc_scalar: float = 1.5
    ema_length: int = 200
    adx_length: int = 14
    atr_length: int = 14
    adx_threshold: float = 20.0


class StrategyEngine:
    """只负责计算指标和生成 1、0、-1 信号。"""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config

    def add_indicators_and_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """使用向量化方式计算技术指标，并生成交易信号。"""

        if len(df) < self.config.ema_length:
            raise ValueError(
                f"K 线数量不足：当前 {len(df)} 根，至少需要 {self.config.ema_length} 根才能计算 EMA。"
            )

        data = df.copy()
        cfg = self.config

        # 布林带：中轨为 20 周期 SMA，上下轨为均线 +/- 2 倍标准差。
        bb = ta.bbands(data["close"], length=cfg.bb_length, std=cfg.bb_std)
        data["bb_lower"] = bb[self._find_indicator_column(bb, "BBL_")]
        data["bb_mid"] = bb[self._find_indicator_column(bb, "BBM_")]
        data["bb_upper"] = bb[self._find_indicator_column(bb, "BBU_")]

        # 肯特纳通道：pandas_ta 默认以 EMA 为中轨，通道宽度来自 ATR 倍数。
        kc = ta.kc(
            high=data["high"],
            low=data["low"],
            close=data["close"],
            length=cfg.kc_length,
            scalar=cfg.kc_scalar,
        )
        data["kc_lower"] = kc[self._find_indicator_column(kc, "KCL")]
        data["kc_mid"] = kc[self._find_indicator_column(kc, "KCB")]
        data["kc_upper"] = kc[self._find_indicator_column(kc, "KCU")]

        data["ema_200"] = ta.ema(data["close"], length=cfg.ema_length)
        data["atr_14"] = ta.atr(data["high"], data["low"], data["close"], length=cfg.atr_length)

        adx = ta.adx(data["high"], data["low"], data["close"], length=cfg.adx_length)
        data["adx_14"] = adx[f"ADX_{cfg.adx_length}"]

        # Squeeze：BB 上轨低于 KC 上轨，且 BB 下轨高于 KC 下轨。
        data["squeeze"] = (data["bb_upper"] < data["kc_upper"]) & (
            data["bb_lower"] > data["kc_lower"]
        )
        data["squeeze_fired"] = data["squeeze"].shift(1).fillna(False) & (~data["squeeze"])

        long_condition = (
            data["squeeze_fired"]
            & (data["close"] > data["bb_upper"])
            & (data["close"] > data["ema_200"])
            & (data["adx_14"] > cfg.adx_threshold)
        )
        short_condition = (
            data["squeeze_fired"]
            & (data["close"] < data["bb_lower"])
            & (data["close"] < data["ema_200"])
            & (data["adx_14"] > cfg.adx_threshold)
        )

        data["signal"] = np.select([long_condition, short_condition], [1, -1], default=0)
        return data.dropna()

    @staticmethod
    def _find_indicator_column(indicator: pd.DataFrame, prefix: str) -> str:
        """兼容 pandas_ta 不同小版本的指标列名格式。"""

        for column in indicator.columns:
            if column.startswith(prefix):
                return column
        raise KeyError(f"未找到以 {prefix} 开头的指标列，实际列名：{indicator.columns.tolist()}")
