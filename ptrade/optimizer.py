"""轻量参数网格搜索模块。"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import pandas as pd

from ptrade.backtest import BacktestConfig, BacktestSimulator, ExitLogic
from ptrade.data_fetcher import DataFetcher, FetchConfig
from ptrade.dataset import filter_by_date
from ptrade.main import parse_exit_logic
from ptrade.strategy import StrategyConfig, StrategyEngine


@dataclass(frozen=True)
class OptimizationJob:
    """单组参数组合。"""

    ema_length: int
    adx_threshold: float
    chandelier_atr_multiplier: float
    risk_per_trade: float
    max_position_fraction: float


def parse_number_list(value: str, cast_type: type[int] | type[float]) -> list[int] | list[float]:
    """解析逗号分隔的参数列表。"""

    return [cast_type(item.strip()) for item in value.split(",") if item.strip()]


def run_single_job(args: tuple[pd.DataFrame, OptimizationJob]) -> dict[str, float]:
    """执行单组参数回测，供单进程和多进程复用。"""

    raw_data, job = args
    return run_single_job_with_date_slice((raw_data, job, None, None))


def run_single_job_with_date_slice(
    args: tuple[pd.DataFrame, OptimizationJob, str | None, str | None],
) -> dict[str, float]:
    """执行单组参数回测，支持指标 warm-up 后再按日期切分信号。"""

    raw_data, job, start_date, end_date = args
    strategy = StrategyEngine(
        StrategyConfig(
            ema_length=job.ema_length,
            adx_threshold=job.adx_threshold,
        )
    )
    signal_data = strategy.add_indicators_and_signals(raw_data)
    signal_data = filter_by_date(signal_data, start_date, end_date)

    simulator = BacktestSimulator(
        BacktestConfig(
            risk_per_trade=job.risk_per_trade,
            max_position_fraction=job.max_position_fraction,
            exit_logic=ExitLogic.CHANDELIER,
            chandelier_atr_multiplier=job.chandelier_atr_multiplier,
        )
    )
    _, metrics = simulator.run(signal_data)

    return {
        "ema_length": float(job.ema_length),
        "adx_threshold": float(job.adx_threshold),
        "chandelier_atr_multiplier": float(job.chandelier_atr_multiplier),
        "final_cash": metrics["final_cash"],
        "total_trades": metrics["total_trades"],
        "win_rate": metrics["win_rate"],
        "max_drawdown": metrics["max_drawdown"],
        "sharpe_ratio": metrics["sharpe_ratio"],
    }


def optimize(raw_data: pd.DataFrame, jobs: list[OptimizationJob], processes: int) -> pd.DataFrame:
    """运行参数网格搜索。"""

    if processes <= 1:
        rows = [run_single_job((raw_data, job)) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=processes) as executor:
            rows = list(executor.map(run_single_job, [(raw_data, job) for job in jobs]))

    return pd.DataFrame(rows).sort_values(
        ["sharpe_ratio", "final_cash"],
        ascending=[False, False],
    )


def optimize_with_date_slice(
    raw_data: pd.DataFrame,
    jobs: list[OptimizationJob],
    start_date: str | None,
    end_date: str | None,
    processes: int,
) -> pd.DataFrame:
    """运行带日期切分的网格搜索，保留 start_date 之前数据作为指标 warm-up。"""

    payload = [(raw_data, job, start_date, end_date) for job in jobs]
    if processes <= 1:
        rows = [run_single_job_with_date_slice(item) for item in payload]
    else:
        with ProcessPoolExecutor(max_workers=processes) as executor:
            rows = list(executor.map(run_single_job_with_date_slice, payload))

    return pd.DataFrame(rows).sort_values(
        ["sharpe_ratio", "final_cash"],
        ascending=[False, False],
    )


def export_heatmap_html(results: pd.DataFrame, output_path: Path, metric: str = "sharpe_ratio") -> None:
    """导出零依赖 HTML 热力图，按 ADX 阈值分组展示 EMA x 吊灯 ATR 倍数。"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metric_values = results[metric]
    metric_min = float(metric_values.min())
    metric_max = float(metric_values.max())

    sections = []
    for adx_threshold in sorted(results["adx_threshold"].unique()):
        subset = results[results["adx_threshold"] == adx_threshold]
        pivot = subset.pivot(
            index="ema_length",
            columns="chandelier_atr_multiplier",
            values=metric,
        ).sort_index()

        header_cells = "".join(f"<th>{column:g}</th>" for column in pivot.columns)
        body_rows = []
        for ema_length, row in pivot.iterrows():
            cells = []
            for value in row:
                cells.append(
                    f'<td style="background:{_heat_color(float(value), metric_min, metric_max)}">'
                    f"{float(value):.3f}</td>"
                )
            body_rows.append(f"<tr><th>{int(ema_length)}</th>{''.join(cells)}</tr>")

        sections.append(
            f"""
            <section>
              <h2>ADX Threshold = {adx_threshold:g}</h2>
              <table>
                <thead><tr><th>EMA \\ Chandelier ATR</th>{header_cells}</tr></thead>
                <tbody>{''.join(body_rows)}</tbody>
              </table>
            </section>
            """
        )

    best = results.iloc[0]
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>参数网格热力图</title>
  <style>
    body {{ margin: 0; padding: 26px; background: #f8fafc; color: #1f2937; font-family: Arial, sans-serif; }}
    h1 {{ margin: 0 0 8px; font-size: 24px; }}
    h2 {{ margin: 26px 0 10px; font-size: 18px; }}
    .summary {{ margin-bottom: 18px; color: #4b5563; }}
    table {{ border-collapse: collapse; background: #fff; border: 1px solid #d8e0ea; }}
    th, td {{ border: 1px solid #d8e0ea; padding: 9px 12px; text-align: right; font-size: 13px; }}
    th {{ background: #eef2f7; font-weight: 700; }}
    td {{ min-width: 74px; }}
  </style>
</head>
<body>
  <h1>参数网格热力图：{metric}</h1>
  <div class="summary">
    最优组合：EMA {int(best['ema_length'])}，
    ADX {best['adx_threshold']:g}，
    Chandelier {best['chandelier_atr_multiplier']:g}，
    Sharpe {best['sharpe_ratio']:.3f}，
    Final Cash {best['final_cash']:.2f}，
    Max DD {best['max_drawdown']:.2%}，
    Trades {int(best['total_trades'])}
  </div>
  {''.join(sections)}
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def _heat_color(value: float, metric_min: float, metric_max: float) -> str:
    """从红到绿生成表格背景色。"""

    if metric_max <= metric_min:
        ratio = 0.5
    else:
        ratio = (value - metric_min) / (metric_max - metric_min)
    red = round(239 - 205 * ratio)
    green = round(68 + 129 * ratio)
    blue = round(68 + 26 * ratio)
    return f"rgb({red},{green},{blue})"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ptrade 参数网格搜索")
    parser.add_argument("--ema-lengths", default="50,100,200", help="逗号分隔 EMA 周期")
    parser.add_argument("--adx-thresholds", default="0,15,20", help="逗号分隔 ADX 阈值")
    parser.add_argument("--chandelier-multipliers", default="2.0,2.5,3.0", help="逗号分隔吊灯 ATR 倍数")
    parser.add_argument("--risk-per-trade", type=float, default=0.015)
    parser.add_argument("--max-position-fraction", type=float, default=1.0)
    parser.add_argument("--since", default="2018-01-01")
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--max-bars", type=int, default=20000)
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--output-dir", default="output/optimizer")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)

    # 保持兼容：优化器固定测试动态吊灯止损，exit parser 用来校验 CLI 语义入口仍可复用。
    parse_exit_logic("chandelier_2.5")

    raw_data = DataFetcher(
        FetchConfig(
            since=args.since,
            max_bars=args.max_bars,
            use_cache=True,
        )
    ).fetch_ohlcv()
    raw_data = filter_by_date(raw_data, None, args.end_date)

    jobs = [
        OptimizationJob(
            ema_length=ema_length,
            adx_threshold=adx_threshold,
            chandelier_atr_multiplier=chandelier_multiplier,
            risk_per_trade=args.risk_per_trade,
            max_position_fraction=args.max_position_fraction,
        )
        for ema_length, adx_threshold, chandelier_multiplier in product(
            parse_number_list(args.ema_lengths, int),
            parse_number_list(args.adx_thresholds, float),
            parse_number_list(args.chandelier_multipliers, float),
        )
    ]

    results = optimize_with_date_slice(raw_data, jobs, args.start_date, args.end_date, processes=args.processes)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "grid_results.csv", index=False)
    export_heatmap_html(results, output_dir / "heatmap.html", metric="sharpe_ratio")

    print("\n========== Grid Search Top 10 ==========")
    print(results.head(10).to_string(index=False))
    print(f"\n结果文件已导出到: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
