"""零依赖 HTML/SVG 可视化对账模块。"""

from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd


class BacktestChart:
    """将 K 线、通道指标和交易记录导出为本地 HTML 图表。"""

    def __init__(self, width: int = 1400, height: int = 760) -> None:
        self.width = width
        self.height = height
        self.margin_left = 72
        self.margin_right = 32
        self.margin_top = 36
        self.margin_bottom = 74

    def export(
        self,
        data: pd.DataFrame,
        trades: pd.DataFrame,
        output_path: Path,
        bars: int = 1200,
    ) -> None:
        """导出最近 bars 根 K 线的策略对账图。"""

        if data.empty:
            raise ValueError("没有可视化数据。")

        chart_data = data.tail(bars).copy()
        chart_trades = self._filter_trades(trades, chart_data.index)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(self._render_html(chart_data, chart_trades), encoding="utf-8")

    def _render_html(self, data: pd.DataFrame, trades: pd.DataFrame) -> str:
        x_step = self._plot_width / max(len(data) - 1, 1)
        min_price = float(data[["low", "bb_lower", "kc_lower", "ema_200"]].min().min())
        max_price = float(data[["high", "bb_upper", "kc_upper", "ema_200"]].max().max())
        price_padding = (max_price - min_price) * 0.06 or max_price * 0.01
        min_price -= price_padding
        max_price += price_padding

        x_by_time = {ts: self.margin_left + idx * x_step for idx, ts in enumerate(data.index)}
        candle_width = max(min(x_step * 0.64, 9), 2)

        candles = []
        for idx, (ts, row) in enumerate(data.iterrows()):
            x = self.margin_left + idx * x_step
            open_y = self._y(float(row["open"]), min_price, max_price)
            close_y = self._y(float(row["close"]), min_price, max_price)
            high_y = self._y(float(row["high"]), min_price, max_price)
            low_y = self._y(float(row["low"]), min_price, max_price)
            body_y = min(open_y, close_y)
            body_h = max(abs(open_y - close_y), 1)
            color = "#159b74" if float(row["close"]) >= float(row["open"]) else "#c2413b"
            title = escape(
                f"{ts}\nO {row['open']:.2f}\nH {row['high']:.2f}\nL {row['low']:.2f}\nC {row['close']:.2f}"
            )
            candles.append(
                f'<g><title>{title}</title>'
                f'<line x1="{x:.2f}" y1="{high_y:.2f}" x2="{x:.2f}" y2="{low_y:.2f}" stroke="{color}" />'
                f'<rect x="{x - candle_width / 2:.2f}" y="{body_y:.2f}" width="{candle_width:.2f}" '
                f'height="{body_h:.2f}" fill="{color}" opacity="0.78" /></g>'
            )

        paths = [
            self._line_path(data, "bb_upper", min_price, max_price, "#2563eb", x_step),
            self._line_path(data, "bb_mid", min_price, max_price, "#64748b", x_step),
            self._line_path(data, "bb_lower", min_price, max_price, "#2563eb", x_step),
            self._line_path(data, "kc_upper", min_price, max_price, "#d97706", x_step),
            self._line_path(data, "kc_lower", min_price, max_price, "#d97706", x_step),
            self._line_path(data, "ema_200", min_price, max_price, "#7c3aed", x_step),
        ]
        markers = self._trade_markers(trades, x_by_time, min_price, max_price)
        y_axis = self._y_axis(min_price, max_price)
        x_axis = self._x_axis(data, x_step)
        title = f"BTC/USDT 4H BB-KC Squeeze 对账图 ({data.index.min()} 至 {data.index.max()})"

        return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>{escape(title)}</title>
  <style>
    body {{ margin: 0; background: #f8fafc; color: #172033; font-family: Arial, sans-serif; }}
    .wrap {{ padding: 22px 28px 30px; }}
    h1 {{ margin: 0 0 14px; font-size: 20px; font-weight: 700; }}
    .legend {{ display: flex; gap: 18px; align-items: center; margin-bottom: 12px; font-size: 13px; color: #42526b; flex-wrap: wrap; }}
    .item {{ display: inline-flex; align-items: center; gap: 6px; }}
    .swatch {{ width: 22px; height: 3px; display: inline-block; border-radius: 2px; }}
    svg {{ width: 100%; height: auto; background: #ffffff; border: 1px solid #d9e2ec; }}
    text {{ fill: #596579; font-size: 11px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>{escape(title)}</h1>
    <div class="legend">
      <span class="item"><span class="swatch" style="background:#2563eb"></span>BB 上/下轨</span>
      <span class="item"><span class="swatch" style="background:#64748b"></span>BB 中轨</span>
      <span class="item"><span class="swatch" style="background:#d97706"></span>KC 上/下轨</span>
      <span class="item"><span class="swatch" style="background:#7c3aed"></span>EMA 200</span>
      <span class="item"><span style="color:#159b74">▲</span>多头开仓/空头平仓</span>
      <span class="item"><span style="color:#c2413b">▼</span>空头开仓/多头平仓</span>
    </div>
    <svg viewBox="0 0 {self.width} {self.height}" role="img">
      <rect x="{self.margin_left}" y="{self.margin_top}" width="{self._plot_width}" height="{self._plot_height}" fill="#fbfdff" />
      {y_axis}
      {x_axis}
      {"".join(candles)}
      {"".join(paths)}
      {markers}
    </svg>
  </div>
</body>
</html>
"""

    def _line_path(
        self,
        data: pd.DataFrame,
        column: str,
        min_price: float,
        max_price: float,
        color: str,
        x_step: float,
    ) -> str:
        points = []
        for idx, value in enumerate(data[column]):
            if pd.isna(value):
                continue
            x = self.margin_left + idx * x_step
            y = self._y(float(value), min_price, max_price)
            points.append(f"{x:.2f},{y:.2f}")
        if not points:
            return ""
        return f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="1.4" opacity="0.86" />'

    def _trade_markers(
        self,
        trades: pd.DataFrame,
        x_by_time: dict[pd.Timestamp, float],
        min_price: float,
        max_price: float,
    ) -> str:
        if trades.empty:
            return ""

        markers = []
        for _, trade in trades.iterrows():
            entry_time = pd.Timestamp(trade["entry_time"])
            exit_time = pd.Timestamp(trade["exit_time"])
            direction = int(trade["direction"])

            if entry_time in x_by_time:
                color = "#159b74" if direction == 1 else "#c2413b"
                symbol = "▲" if direction == 1 else "▼"
                y = self._y(float(trade["entry_price"]), min_price, max_price)
                markers.append(self._marker(x_by_time[entry_time], y, symbol, color, "开仓", trade))

            if exit_time in x_by_time:
                color = "#c2413b" if direction == 1 else "#159b74"
                symbol = "▼" if direction == 1 else "▲"
                y = self._y(float(trade["exit_price"]), min_price, max_price)
                markers.append(self._marker(x_by_time[exit_time], y, symbol, color, "平仓", trade))

        return "".join(markers)

    @staticmethod
    def _marker(x: float, y: float, symbol: str, color: str, label: str, trade: pd.Series) -> str:
        title = escape(
            f"{label}\n方向: {'多' if int(trade['direction']) == 1 else '空'}"
            f"\n入场: {trade['entry_price']:.2f}\n出场: {trade['exit_price']:.2f}"
            f"\nPnL: {trade['pnl']:.2f}\n原因: {trade['exit_reason']}"
        )
        return (
            f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="middle" font-size="17" '
            f'font-weight="700" fill="{color}"><title>{title}</title>{symbol}</text>'
        )

    def _y_axis(self, min_price: float, max_price: float) -> str:
        rows = []
        for idx in range(6):
            price = min_price + (max_price - min_price) * idx / 5
            y = self._y(price, min_price, max_price)
            rows.append(
                f'<line x1="{self.margin_left}" y1="{y:.2f}" x2="{self.width - self.margin_right}" '
                f'y2="{y:.2f}" stroke="#edf2f7" />'
                f'<text x="{self.margin_left - 8}" y="{y + 4:.2f}" text-anchor="end">{price:,.0f}</text>'
            )
        return "".join(rows)

    def _x_axis(self, data: pd.DataFrame, x_step: float) -> str:
        rows = []
        tick_count = min(8, len(data))
        for idx in range(tick_count):
            row_idx = round((len(data) - 1) * idx / max(tick_count - 1, 1))
            x = self.margin_left + row_idx * x_step
            label = data.index[row_idx].strftime("%Y-%m-%d")
            rows.append(
                f'<text x="{x:.2f}" y="{self.height - 30}" text-anchor="middle">{label}</text>'
            )
        return "".join(rows)

    def _y(self, price: float, min_price: float, max_price: float) -> float:
        return self.margin_top + (max_price - price) / (max_price - min_price) * self._plot_height

    def _filter_trades(self, trades: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
        if trades.empty:
            return trades
        start = index.min()
        end = index.max()
        filtered = trades.copy()
        filtered["entry_time"] = pd.to_datetime(filtered["entry_time"], utc=True)
        filtered["exit_time"] = pd.to_datetime(filtered["exit_time"], utc=True)
        return filtered[(filtered["entry_time"] >= start) & (filtered["exit_time"] <= end)]

    @property
    def _plot_width(self) -> int:
        return self.width - self.margin_left - self.margin_right

    @property
    def _plot_height(self) -> int:
        return self.height - self.margin_top - self.margin_bottom
