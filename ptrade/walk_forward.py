"""Walk-Forward Analysis 滚动推进验证。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ptrade.backtest import BacktestConfig, BacktestSimulator, ExitLogic
from ptrade.data_fetcher import DataFetcher, FetchConfig
from ptrade.dataset import filter_by_date
from ptrade.optimizer import OptimizationJob, optimize_with_date_slice, parse_number_list
from ptrade.strategy import StrategyConfig, StrategyEngine


@dataclass(frozen=True)
class WalkForwardFold:
    """单个 WFA 切片。"""

    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def generate_rolling_folds(
    start_date: str,
    end_date: str,
    train_months: int,
    test_months: int,
    step_months: int,
) -> list[WalkForwardFold]:
    """生成移动窗口 WFA 切片。"""

    if step_months < test_months:
        raise ValueError("step_months 不能小于 test_months，否则 OOS 测试区间会重叠。")

    folds: list[WalkForwardFold] = []
    train_start = pd.Timestamp(start_date, tz="UTC")
    final_end = pd.Timestamp(end_date, tz="UTC")
    fold_id = 1

    while True:
        train_end = train_start + pd.DateOffset(months=train_months) - pd.Timedelta(seconds=1)
        test_start = train_end + pd.Timedelta(seconds=1)
        test_end = test_start + pd.DateOffset(months=test_months) - pd.Timedelta(seconds=1)
        if test_start > final_end:
            break
        if test_end > final_end:
            test_end = final_end

        folds.append(
            WalkForwardFold(
                fold_id=fold_id,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
        fold_id += 1
        train_start = train_start + pd.DateOffset(months=step_months)

    return folds


def run_walk_forward(
    raw_data: pd.DataFrame,
    folds: list[WalkForwardFold],
    jobs: list[OptimizationJob],
    min_train_trades: int,
    min_adx_threshold: float,
    max_ema_length: int,
    initial_cash: float,
    processes: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """逐折训练选参，并拼接 OOS 资金曲线。"""

    fold_rows: list[dict[str, float | int | str]] = []
    equity_parts: list[pd.DataFrame] = []
    current_cash = initial_cash

    for fold in folds:
        train_results = optimize_with_date_slice(
            raw_data=raw_data,
            jobs=jobs,
            start_date=fold.train_start.isoformat(),
            end_date=fold.train_end.isoformat(),
            processes=processes,
        )
        candidates = select_candidates(
            train_results=train_results,
            min_train_trades=min_train_trades,
            min_adx_threshold=min_adx_threshold,
            max_ema_length=max_ema_length,
        )
        if candidates.empty:
            candidates = train_results
        selected = candidates.iloc[0]

        test_equity, test_metrics = run_oos_fold(
            raw_data=raw_data,
            fold=fold,
            selected=selected,
            initial_cash=current_cash,
        )
        if not test_equity.empty:
            current_cash = float(test_equity["equity"].iloc[-1])
            equity_parts.append(test_equity.assign(fold_id=fold.fold_id))

        fold_rows.append(
            {
                "fold_id": fold.fold_id,
                "train_start": fold.train_start.isoformat(),
                "train_end": fold.train_end.isoformat(),
                "test_start": fold.test_start.isoformat(),
                "test_end": fold.test_end.isoformat(),
                "ema_length": int(selected["ema_length"]),
                "adx_threshold": float(selected["adx_threshold"]),
                "chandelier_atr_multiplier": float(selected["chandelier_atr_multiplier"]),
                "train_sharpe": float(selected["sharpe_ratio"]),
                "train_trades": int(selected["total_trades"]),
                "test_final_cash": float(test_metrics["final_cash"]),
                "test_trades": int(test_metrics["total_trades"]),
                "test_win_rate": float(test_metrics["win_rate"]),
                "test_max_drawdown": float(test_metrics["max_drawdown"]),
                "test_sharpe": float(test_metrics["sharpe_ratio"]),
            }
        )

    equity_curve = pd.concat(equity_parts) if equity_parts else pd.DataFrame()
    fold_frame = pd.DataFrame(fold_rows)
    summary = calculate_wfa_summary(equity_curve, initial_cash, fold_frame)
    return fold_frame, equity_curve, summary


def select_candidates(
    train_results: pd.DataFrame,
    min_train_trades: int,
    min_adx_threshold: float,
    max_ema_length: int,
) -> pd.DataFrame:
    """应用业务逻辑护栏，避免优化器选出违背策略基因的参数。"""

    return train_results[
        (train_results["total_trades"] >= min_train_trades)
        & (train_results["adx_threshold"] >= min_adx_threshold)
        & (train_results["ema_length"] <= max_ema_length)
    ]


def run_oos_fold(
    raw_data: pd.DataFrame,
    fold: WalkForwardFold,
    selected: pd.Series,
    initial_cash: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """用训练期选出的固定参数运行单个 OOS 区间。"""

    strategy = StrategyEngine(
        StrategyConfig(
            ema_length=int(selected["ema_length"]),
            adx_threshold=float(selected["adx_threshold"]),
        )
    )
    warm_data = filter_by_date(raw_data, None, fold.test_end.isoformat())
    signal_data = strategy.add_indicators_and_signals(warm_data)
    signal_data = filter_by_date(signal_data, fold.test_start.isoformat(), fold.test_end.isoformat())

    simulator = BacktestSimulator(
        BacktestConfig(
            initial_cash=initial_cash,
            risk_per_trade=0.015,
            max_position_fraction=1.0,
            exit_logic=ExitLogic.CHANDELIER,
            chandelier_atr_multiplier=float(selected["chandelier_atr_multiplier"]),
        )
    )
    return simulator.run(signal_data)


def calculate_wfa_summary(
    equity_curve: pd.DataFrame,
    initial_cash: float,
    fold_frame: pd.DataFrame,
    bars_per_year: int = 365 * 6,
) -> dict[str, float]:
    """计算拼接 OOS 曲线的整体摘要。"""

    if equity_curve.empty:
        return {
            "initial_cash": initial_cash,
            "final_cash": initial_cash,
            "total_return": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "folds": 0.0,
            "total_oos_trades": 0.0,
        }

    equity = equity_curve["equity"]
    returns = equity.pct_change().replace([float("inf"), float("-inf")], pd.NA).dropna()
    drawdown = equity / equity.cummax() - 1.0
    final_cash = float(equity.iloc[-1])
    if not returns.empty and returns.std(ddof=0) > 0:
        sharpe_ratio = float(returns.mean() / returns.std(ddof=0) * (bars_per_year**0.5))
    else:
        sharpe_ratio = 0.0

    return {
        "initial_cash": initial_cash,
        "final_cash": final_cash,
        "total_return": final_cash / initial_cash - 1.0,
        "max_drawdown": float(drawdown.min()),
        "sharpe_ratio": sharpe_ratio,
        "folds": float(len(fold_frame)),
        "total_oos_trades": float(fold_frame["test_trades"].sum()) if not fold_frame.empty else 0.0,
    }


def export_summary_html(fold_frame: pd.DataFrame, summary: dict[str, float], output_path: Path) -> None:
    """导出 WFA 零依赖 HTML 摘要。"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in fold_frame.iterrows():
        rows.append(
            "<tr>"
            f"<td>{int(row['fold_id'])}</td>"
            f"<td>{row['train_start'][:10]} 至 {row['train_end'][:10]}</td>"
            f"<td>{row['test_start'][:10]} 至 {row['test_end'][:10]}</td>"
            f"<td>{int(row['ema_length'])}</td>"
            f"<td>{row['adx_threshold']:.0f}</td>"
            f"<td>{row['chandelier_atr_multiplier']:.1f}</td>"
            f"<td>{row['train_sharpe']:.3f}</td>"
            f"<td>{row['test_sharpe']:.3f}</td>"
            f"<td>{row['test_max_drawdown']:.2%}</td>"
            f"<td>{int(row['test_trades'])}</td>"
            f"</tr>"
        )

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>Walk-Forward Analysis</title>
  <style>
    body {{ margin: 0; padding: 26px; background: #f8fafc; color: #1f2937; font-family: Arial, sans-serif; }}
    h1 {{ margin: 0 0 12px; font-size: 24px; }}
    .cards {{ display: flex; gap: 12px; margin-bottom: 20px; flex-wrap: wrap; }}
    .card {{ background: #fff; border: 1px solid #d8e0ea; padding: 12px 16px; }}
    .label {{ color: #64748b; font-size: 12px; }}
    .value {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
    table {{ border-collapse: collapse; background: #fff; border: 1px solid #d8e0ea; }}
    th, td {{ border: 1px solid #d8e0ea; padding: 8px 10px; text-align: right; font-size: 13px; }}
    th {{ background: #eef2f7; }}
  </style>
</head>
<body>
  <h1>Walk-Forward Analysis</h1>
  <div class="cards">
    <div class="card"><div class="label">Final Cash</div><div class="value">{summary['final_cash']:.2f}</div></div>
    <div class="card"><div class="label">Total Return</div><div class="value">{summary['total_return']:.2%}</div></div>
    <div class="card"><div class="label">Max Drawdown</div><div class="value">{summary['max_drawdown']:.2%}</div></div>
    <div class="card"><div class="label">Sharpe Ratio</div><div class="value">{summary['sharpe_ratio']:.2f}</div></div>
    <div class="card"><div class="label">OOS Trades</div><div class="value">{int(summary['total_oos_trades'])}</div></div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Fold</th><th>Train</th><th>Test</th><th>EMA</th><th>ADX</th><th>CH</th>
        <th>Train Sharpe</th><th>Test Sharpe</th><th>Test Max DD</th><th>Trades</th>
      </tr>
    </thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ptrade Rolling Walk-Forward Analysis")
    parser.add_argument("--start-date", default="2018-01-01")
    parser.add_argument("--end-date", default="2026-05-16")
    parser.add_argument("--train-months", type=int, default=24)
    parser.add_argument("--test-months", type=int, default=6)
    parser.add_argument("--step-months", type=int, default=6)
    parser.add_argument("--ema-lengths", default="50,100,200")
    parser.add_argument("--adx-thresholds", default="0,15,20")
    parser.add_argument("--chandelier-multipliers", default="2.0,2.5,3.0")
    parser.add_argument("--min-train-trades", type=int, default=20)
    parser.add_argument("--min-adx-threshold", type=float, default=15.0)
    parser.add_argument("--max-ema-length", type=int, default=200)
    parser.add_argument("--initial-cash", type=float, default=10_000.0)
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--output-dir", default="output/walk_forward")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)

    raw_data = DataFetcher(
        FetchConfig(
            since=args.start_date,
            max_bars=20000,
            use_cache=True,
        )
    ).fetch_ohlcv()

    folds = generate_rolling_folds(
        start_date=args.start_date,
        end_date=args.end_date,
        train_months=args.train_months,
        test_months=args.test_months,
        step_months=args.step_months,
    )
    jobs = [
        OptimizationJob(
            ema_length=ema_length,
            adx_threshold=adx_threshold,
            chandelier_atr_multiplier=chandelier_multiplier,
            risk_per_trade=0.015,
            max_position_fraction=1.0,
        )
        for ema_length in parse_number_list(args.ema_lengths, int)
        for adx_threshold in parse_number_list(args.adx_thresholds, float)
        for chandelier_multiplier in parse_number_list(args.chandelier_multipliers, float)
    ]

    fold_frame, equity_curve, summary = run_walk_forward(
        raw_data=raw_data,
        folds=folds,
        jobs=jobs,
        min_train_trades=args.min_train_trades,
        min_adx_threshold=args.min_adx_threshold,
        max_ema_length=args.max_ema_length,
        initial_cash=args.initial_cash,
        processes=args.processes,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fold_frame.to_csv(output_dir / "folds.csv", index=False)
    equity_curve.to_csv(output_dir / "walk_forward_equity.csv", index_label="timestamp")
    export_summary_html(fold_frame, summary, output_dir / "summary.html")

    print("\n========== Walk-Forward Summary ==========")
    print(f"Folds: {int(summary['folds'])}")
    print(f"Initial Cash: {summary['initial_cash']:,.2f}")
    print(f"Final Cash: {summary['final_cash']:,.2f}")
    print(f"Total Return: {summary['total_return']:.2%}")
    print(f"Max Drawdown: {summary['max_drawdown']:.2%}")
    print(f"Sharpe Ratio: {summary['sharpe_ratio']:.2f}")
    print(f"OOS Trades: {int(summary['total_oos_trades'])}")
    print(f"\n结果文件已导出到: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
