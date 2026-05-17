"""控制台输出和 CSV 导出。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def print_signal_diagnostics(data: pd.DataFrame) -> None:
    """打印信号诊断信息，帮助判断样本量是否足够。"""

    if data.empty:
        print("\n========== 信号诊断 ==========")
        print("有效 K 线数量: 0")
        return

    long_signals = int((data["signal"] == 1).sum())
    short_signals = int((data["signal"] == -1).sum())
    print("\n========== 信号诊断 ==========")
    print(f"有效 K 线数量: {len(data):,}")
    print(f"数据区间: {data.index.min()} 至 {data.index.max()}")
    print(f"Squeeze 挤压 K 线数: {int(data['squeeze'].sum()):,}")
    print(f"Squeeze Fired 释放次数: {int(data['squeeze_fired'].sum()):,}")
    print(f"做多信号数: {long_signals}")
    print(f"做空信号数: {short_signals}")
    print(f"总信号数: {long_signals + short_signals}")


def print_metrics(metrics: dict[str, float]) -> None:
    """按要求在控制台打印核心评估指标。"""

    print("\n========== 回测结果 ==========")
    print(f"初始资金: {metrics['initial_cash']:,.2f} USDT")
    print(f"最终资金: {metrics['final_cash']:,.2f} USDT")
    print(f"总交易次数: {int(metrics['total_trades'])}")
    print(f"胜率: {metrics['win_rate']:.2%}")
    print(f"最大回撤 (Max Drawdown): {metrics['max_drawdown']:.2%}")
    print(f"夏普比率 (Sharpe Ratio): {metrics['sharpe_ratio']:.2f}")


def export_results(output_dir: Path, equity_curve: pd.DataFrame, trades: pd.DataFrame) -> None:
    """导出资金曲线和交易明细，方便后续复盘。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    equity_curve.to_csv(output_dir / "equity_curve.csv", index_label="timestamp")
    trades.to_csv(output_dir / "trades.csv", index=False)
