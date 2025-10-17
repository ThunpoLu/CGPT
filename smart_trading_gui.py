import os
import warnings
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

# Optional, used by GUI-only features; core will not depend on it
try:
    import requests  # noqa: F401
except Exception:
    requests = None  # type: ignore

# Matplotlib and Tkinter are used by the GUI; keep imports but avoid in core
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import tkinter as tk
from tkinter import ttk, messagebox

warnings.filterwarnings("ignore")

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


class BacktestError(Exception):
    """Domain-specific exception for backtest issues (no GUI dependency)."""


@dataclass
class Trade:
    date: pd.Timestamp
    type: str  # BUY/SELL/STOP_LOSS
    price: float
    shares: float
    value: float
    fee: float
    signal: str
    slippage: float = 0.0


class SmartPositionV3Backtester:
    def __init__(self):
        # Strategy parameters
        self.SHORT = 5
        self.MID = 20
        self.LONG = 60
        self.VOLR = 1.25
        self.MACDF = 12
        self.MACDS = 26
        self.MACDM = 9
        self.RSI_N = 14
        self.ATR_N = 14

        self.VOL_FLOW_WEIGHT = 0.8
        self.SENT_WEIGHT = 0.6
        self.MARKET_FILTER = 1

        self.MAX_POS_PCT = 100
        self.STOP_LOSS_PCT = 6.0
        self.TRAIL_ATR_MULT = 2.0
        self.COOLDOWN_DAYS = 3
        self.SLIPPAGE_PCT = 0.2 / 100
        self.FEE_PCT = 0.1 / 100
        self.USE_NEWS = 0
        self.USE_CN_NEWS = 0
        self.USE_GLOBAL_NEWS = 0

        # Trade frequency limits (apply to buy-side only; sells always allowed)
        self.MIN_TRADES_PER_WEEK = 0  # Do not force trades
        self.MAX_TRADES_PER_WEEK = 3

        # Fee settings
        self.FEE_RATE = 0.0005  # percent of trade value
        self.MIN_FEE = 5.0      # absolute min fee
        self.FIXED_FEE = 0.0    # fixed component per trade

        # Backtest state
        self.position_shares: float = 0.0
        self.cash: float = 0.0
        self.portfolio_value: float = 0.0
        self.trades: List[Dict] = []
        self.signals_df: Optional[pd.DataFrame] = None
        self.symbol_meta: Dict[str, str] = {}
        self.daily_news_map: Dict[str, List[Dict]] = {}
        self.initial_capital: float = 0.0
        self.symbol: str = ""

        # Average cost basis for stop-loss calculation
        self.avg_cost_price: float = 0.0

    # ===================== Indicators =====================
    def calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        data = data.sort_index()

        # Ensure columns exist
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            if col not in data.columns and col.lower() in data.columns:
                data[col] = data[col.lower()]
        required = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing = [c for c in required if c not in data.columns]
        if missing:
            raise BacktestError(f"Data missing required columns: {missing}")

        # MAs and Volume MA
        data['MA_S'] = data['Close'].rolling(window=self.SHORT, min_periods=1).mean()
        data['MA_M'] = data['Close'].rolling(window=self.MID, min_periods=1).mean()
        data['MA_L'] = data['Close'].rolling(window=self.LONG, min_periods=1).mean()
        data['VOL_M'] = data['Volume'].rolling(window=self.MID, min_periods=1).mean()

        # MACD
        data['EMA_F'] = data['Close'].ewm(span=self.MACDF, adjust=False).mean()
        data['EMA_S'] = data['Close'].ewm(span=self.MACDS, adjust=False).mean()
        data['DIF'] = data['EMA_F'] - data['EMA_S']
        data['DEA'] = data['DIF'].ewm(span=self.MACDM, adjust=False).mean()
        data['MACD_H'] = 2 * (data['DIF'] - data['DEA'])

        # RSI
        delta = data['Close'].diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.ewm(span=self.RSI_N, adjust=False).mean()
        avg_loss = loss.ewm(span=self.RSI_N, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        data['RSI_VAL'] = 100 - (100 / (1 + rs))
        data['RSI_VAL'] = data['RSI_VAL'].fillna(50.0)

        # ATR (simple rolling TR mean)
        tr1 = (data['High'] - data['Low']).abs()
        tr2 = (data['High'] - data['Close'].shift(1)).abs()
        tr3 = (data['Low'] - data['Close'].shift(1)).abs()
        data['TR'] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        data['ATR'] = data['TR'].rolling(window=self.ATR_N, min_periods=1).mean()

        # External placeholders
        data['NETFLOWS'] = data.get('NETFLOWS', pd.Series(0.0, index=data.index))
        data['NEWS_SENT'] = data.get('NEWS_SENT', pd.Series(0.0, index=data.index))
        data['SECTOR_SCORE'] = data.get('SECTOR_SCORE', pd.Series(0.0, index=data.index))

        # Normalized scores
        data['nf_score'] = ((data['NETFLOWS'] + 1) / 2) * 25
        data['news_score'] = ((data['NEWS_SENT'] + 1) / 2) * 25
        data['sector_score'] = ((data['SECTOR_SCORE'] + 1) / 2) * 15

        data = data.ffill().bfill()
        return data

    # ===================== Signals =====================
    def calculate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy().sort_index()

        # Trend score
        trend_strong = (data['MA_S'] > data['MA_M']) & (data['MA_M'] > data['MA_L'])
        trend_weak = (data['MA_S'] > data['MA_M']) | (data['MA_M'] > data['MA_L'])
        data['trend_score'] = np.select([trend_strong, trend_weak], [35, 18], default=0)

        # Volume score
        vol_condition1 = data['Volume'] > data['VOL_M'] * self.VOLR
        vol_condition2 = data['Volume'] > data['VOL_M']
        data['vol_score'] = np.select([vol_condition1, vol_condition2], [20, 8], default=0)

        # Momentum score
        mom_strong = (data['MACD_H'] > 0) & (data['DIF'] > data['DEA'])
        mom_weak = (data['MACD_H'] > 0) | (data['DIF'] > data['DEA'])
        data['mom_score'] = np.select([mom_strong, mom_weak], [20, 8], default=0)

        # RSI score
        rsi_mid = (data['RSI_VAL'] < 70) & (data['RSI_VAL'] > 30)
        rsi_low = data['RSI_VAL'] <= 30
        data['rsi_score'] = np.select([rsi_mid, rsi_low], [10, 4], default=0)

        # Aggregate score
        data['raw_score'] = (
            data['trend_score'] + data['vol_score'] + data['mom_score'] + data['rsi_score']
            + data['nf_score'] * self.VOL_FLOW_WEIGHT
            + data['news_score'] * self.SENT_WEIGHT
            + data['sector_score']
        )
        data['score'] = data['raw_score']

        # Market filter
        market_ma = data['Close'].rolling(window=20, min_periods=1).mean()
        market_up = market_ma > market_ma.shift(1)
        data['MARKET_OK'] = np.where(self.MARKET_FILTER == 1, market_up, True)
        data['MARKET_OK'] = data['MARKET_OK'].astype(bool)

        # Regimes
        data['BULL'] = (data['MA_S'] > data['MA_M']) & (data['MA_M'] > data['MA_L'])
        data['BEAR'] = (data['MA_S'] < data['MA_M']) & (data['MA_M'] < data['MA_L'])

        # Signals (more consistent criteria)
        ma_cross_up = (data['MA_S'] > data['MA_M']) & (data['MA_S'].shift(1) <= data['MA_M'].shift(1))
        ma_cross_down = (data['MA_M'] > data['MA_S']) & (data['MA_M'].shift(1) <= data['MA_S'].shift(1))

        data['建仓'] = (
            ma_cross_up & (data['MACD_H'] > 0) & (data['Volume'] > data['VOL_M'])
            & (data['RSI_VAL'] < 75) & data['MARKET_OK'] & (data['score'] >= 55)
        )

        data['加仓'] = (
            data['BULL'] & (data['MACD_H'] > data['MACD_H'].shift(1))
            & (data['score'] >= 65) & data['MARKET_OK']
        )

        data['减仓'] = (
            (data['DEA'] > data['DIF'])
            | ((data['RSI_VAL'] > 70) & (data['MACD_H'] < data['MACD_H'].shift(1)))
            | (data['score'] < 45)
        )

        data['平仓'] = ma_cross_down | ((data['RSI_VAL'] < 30) & (data['DIF'] < data['DEA']))
        data['空仓'] = data['BEAR'] & (data['MACD_H'] < 0) & (data['score'] < 35)

        # Position sizing
        conditions = [data['score'] >= 85, data['score'] >= 70, data['score'] >= 55, data['score'] >= 40]
        choices = [1.0, 0.75, 0.5, 0.25]
        base_pos = np.select(conditions, choices, default=0.0)
        volatility_adj = np.where(data['ATR'] > 0, 1 / (1 + data['ATR'] / self.TRAIL_ATR_MULT), 1)
        data['pos_pct'] = np.clip(base_pos * volatility_adj * (self.MAX_POS_PCT / 100), 0, 1)

        # Ensure no NaN
        bool_cols = ['建仓', '加仓', '减仓', '平仓', '空仓', 'BULL', 'BEAR', 'MARKET_OK']
        for c in bool_cols:
            data[c] = data[c].fillna(False).astype(bool)
        data['pos_pct'] = data['pos_pct'].fillna(0.0).astype(float)

        return data

    # ===================== Fees =====================
    def calculate_fee(self, trade_amount: float) -> float:
        fee = max(trade_amount * self.FEE_RATE, self.MIN_FEE) + self.FIXED_FEE
        return float(fee)

    # ===================== News (optional, simplified) =====================
    def build_news_sentiment_series(self, symbol: str, date_index: pd.DatetimeIndex) -> pd.Series:
        # Keep function placeholder-compatible; use zeros by default to avoid rate limits
        idx = pd.to_datetime(date_index)
        self.daily_news_map = {d.strftime('%Y-%m-%d'): [] for d in idx}
        return pd.Series(np.zeros(len(idx)), index=idx)

    # ===================== Backtest =====================
    def backtest(
        self,
        df: pd.DataFrame,
        initial_capital: float = 100000.0,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        progress_cb: Optional[Callable[[pd.Timestamp, List[Dict]], None]] = None,
    ) -> pd.DataFrame:
        if df is None or len(df) == 0:
            raise BacktestError("No input data for backtest.")

        # Date range filter
        data = df.copy().sort_index()
        if start_date and end_date:
            mask = (data.index >= pd.to_datetime(start_date)) & (data.index <= pd.to_datetime(end_date))
            data = data.loc[mask]
        if data.empty:
            raise BacktestError("No data in the selected date range.")

        # Indicators
        data = self.calculate_technical_indicators(data)

        # Optional news integration
        if getattr(self, 'USE_NEWS', 0) == 1 or getattr(self, 'USE_CN_NEWS', 0) == 1 or getattr(self, 'USE_GLOBAL_NEWS', 0) == 1:
            try:
                news_series = self.build_news_sentiment_series(self.symbol, data.index)
                data['NEWS_SENT'] = news_series.reindex(data.index).fillna(0.0)
                data['news_score'] = ((data['NEWS_SENT'] + 1) / 2) * 25
            except Exception:
                # Fail safe: keep zeros
                data['NEWS_SENT'] = 0.0
                data['news_score'] = 0.0

        # Signals
        data = self.calculate_signals(data)

        # Series shortcuts
        close = data['Close'].astype(float)
        pos_pct = data['pos_pct'].astype(float)

        # Initialize state
        cash = float(initial_capital)
        position_shares = 0.0
        avg_cost_price = 0.0
        trades: List[Trade] = []
        weekly_trades: Dict[str, int] = {}
        last_buy_date: Optional[pd.Timestamp] = None

        position_history: List[Dict] = []

        for i, current_date in enumerate(data.index):
            current_price = float(close.iat[i])

            # Proceeds and portfolio value at start of day
            current_position_value = position_shares * current_price
            portfolio_value = cash + current_position_value

            # Stop-loss (sell-all) if threshold breached; sells are always allowed
            if position_shares > 0 and avg_cost_price > 0:
                profit_pct = (current_price - avg_cost_price) / max(1e-12, avg_cost_price) * 100.0
                if profit_pct <= -self.STOP_LOSS_PCT:
                    shares_to_sell = position_shares
                    slippage = shares_to_sell * current_price * self.SLIPPAGE_PCT
                    trade_amount = shares_to_sell * current_price - slippage
                    fee = self.calculate_fee(max(trade_amount, 0.0))
                    proceeds = max(trade_amount - fee, 0.0)

                    cash += proceeds
                    position_shares = 0.0
                    avg_cost_price = 0.0

                    trades.append(Trade(
                        date=current_date, type='STOP_LOSS', price=current_price,
                        shares=shares_to_sell, value=trade_amount, fee=fee, slippage=slippage, signal='止损'
                    ).__dict__)

                    # Recompute PV after forced sell
                    current_position_value = 0.0
                    portfolio_value = cash

            # Callback with any news entries
            if progress_cb is not None:
                day_str = current_date.strftime('%Y-%m-%d')
                entries = self.daily_news_map.get(day_str, [])
                progress_cb(current_date, entries)

            # Weekly key
            week_key = current_date.strftime('%Y-%W')
            if week_key not in weekly_trades:
                weekly_trades[week_key] = 0

            # Signals for the day
            build_signal = bool(data['建仓'].iat[i])
            add_signal = bool(data['加仓'].iat[i])
            reduce_signal = bool(data['减仓'].iat[i])
            close_signal = bool(data['平仓'].iat[i])
            empty_signal = bool(data['空仓'].iat[i])

            # Target position percent
            target_pct = float(pos_pct.iat[i])
            if close_signal or empty_signal:
                target_pct = 0.0
            elif reduce_signal:
                target_pct = max(target_pct * 0.5, 0.0)
            elif build_signal or add_signal:
                target_pct = min(target_pct, 1.0)

            target_value = portfolio_value * target_pct
            trade_value = target_value - current_position_value

            is_buy = trade_value > 1e-6
            is_sell = trade_value < -1e-6

            # Cooldown applies to buys only
            if is_buy and last_buy_date is not None:
                if (current_date - last_buy_date).days < self.COOLDOWN_DAYS:
                    is_buy = False

            # Weekly limit applies to buys only
            if is_buy and weekly_trades[week_key] >= self.MAX_TRADES_PER_WEEK:
                is_buy = False

            if is_buy:
                desired_shares = trade_value / current_price
                desired_shares = max(desired_shares, 0.0)

                # Account for fees and slippage; compute affordable shares
                # Approximate: total_cost = shares * price * (1 + slippage_pct + fee_rate) + fixed;
                # Also respect MIN_FEE
                unit_cost_factor = (1 + self.SLIPPAGE_PCT + self.FEE_RATE)
                if unit_cost_factor <= 0:
                    unit_cost_factor = 1.0

                # Optimistic affordable shares ignoring min fee
                affordable_shares = max((cash - self.MIN_FEE - self.FIXED_FEE) / (current_price * unit_cost_factor), 0.0)
                shares_to_buy = float(min(desired_shares, affordable_shares))

                if shares_to_buy > 0:
                    # Recalculate exact cash movements
                    slippage = shares_to_buy * current_price * self.SLIPPAGE_PCT
                    trade_amount = shares_to_buy * current_price + slippage
                    fee = self.calculate_fee(trade_amount)
                    total_cost = trade_amount + fee

                    if total_cost <= cash + 1e-9:
                        cash -= total_cost
                        new_total_shares = position_shares + shares_to_buy
                        if new_total_shares > 0:
                            # Update VWAP-like average cost
                            prev_cost_total = position_shares * avg_cost_price
                            new_cost_total = prev_cost_total + shares_to_buy * current_price + slippage + fee
                            avg_cost_price = new_cost_total / max(new_total_shares, 1e-12)
                        position_shares = new_total_shares

                        weekly_trades[week_key] += 1
                        last_buy_date = current_date

                        trades.append(Trade(
                            date=current_date, type='BUY', price=current_price,
                            shares=shares_to_buy, value=trade_amount, fee=fee, slippage=slippage,
                            signal='建仓' if build_signal else '加仓'
                        ).__dict__)

            elif is_sell:
                desired_shares = abs(trade_value) / current_price
                shares_to_sell = min(desired_shares, position_shares)
                shares_to_sell = float(max(shares_to_sell, 0.0))
                if shares_to_sell > 0:
                    slippage = shares_to_sell * current_price * self.SLIPPAGE_PCT
                    trade_amount = shares_to_sell * current_price - slippage
                    fee = self.calculate_fee(max(trade_amount, 0.0))
                    proceeds = max(trade_amount - fee, 0.0)

                    cash += proceeds
                    position_shares -= shares_to_sell

                    # Reset cost basis only when fully flat
                    if position_shares <= 1e-9:
                        position_shares = 0.0
                        avg_cost_price = 0.0

                    trades.append(Trade(
                        date=current_date, type='SELL', price=current_price,
                        shares=shares_to_sell, value=trade_amount, fee=fee, slippage=slippage,
                        signal='平仓' if (close_signal or empty_signal) else '减仓'
                    ).__dict__)

            # Update portfolio snapshot for the day
            current_position_value = position_shares * current_price
            portfolio_value = cash + current_position_value
            position_pct_today = (current_position_value / portfolio_value) if portfolio_value > 0 else 0.0

            position_history.append({
                'date': current_date,
                'portfolio_value': float(portfolio_value),
                'position_pct': float(position_pct_today),
                'price': float(current_price),
                'shares': float(position_shares),
                'cash': float(cash),
                'score': float(data['score'].iat[i]) if 'score' in data.columns else 0.0,
                'MA_S': float(data['MA_S'].iat[i]),
                'MA_M': float(data['MA_M'].iat[i]),
                'MA_L': float(data['MA_L'].iat[i]),
                '建仓': bool(data['建仓'].iat[i]),
                '加仓': bool(data['加仓'].iat[i]),
                '减仓': bool(data['减仓'].iat[i]),
                '平仓': bool(data['平仓'].iat[i]),
                '空仓': bool(data['空仓'].iat[i]),
                'pos_pct': float(data['pos_pct'].iat[i]),
            })

        if not position_history:
            raise BacktestError("No backtest results generated.")

        results_df = pd.DataFrame(position_history).set_index('date')

        # Store for metrics and charts
        self.trades = [t.__dict__ if hasattr(t, '__dict__') else t for t in trades]
        self.signals_df = results_df
        self.initial_capital = float(initial_capital)

        return results_df

    # ===================== Metrics =====================
    def calculate_performance_metrics(self) -> Dict[str, float]:
        if self.signals_df is None or self.signals_df.empty:
            return {}
        df = self.signals_df
        returns = df['portfolio_value'].pct_change().dropna()
        if returns.empty:
            return {}

        total_return_pct = (df['portfolio_value'].iloc[-1] / max(self.initial_capital, 1e-12) - 1.0) * 100.0
        days = max((df.index[-1] - df.index[0]).days, 1)
        annual_return = (1.0 + total_return_pct / 100.0) ** (365.0 / days) - 1.0

        volatility = (returns.std() * np.sqrt(252.0)) if len(returns) > 1 else 0.0
        risk_free_rate = 0.02
        sharpe = (annual_return - risk_free_rate) / volatility if volatility > 1e-12 else 0.0

        cumulative = (1.0 + returns).cumprod()
        peak = cumulative.cummax()
        drawdown = (cumulative - peak) / peak
        max_drawdown_pct = float(drawdown.min() * 100.0)

        weekly_trades: Dict[str, int] = {}
        for t in self.trades:
            d = t['date'] if isinstance(t['date'], pd.Timestamp) else pd.to_datetime(t['date'])
            key = d.strftime('%Y-%W')
            weekly_trades[key] = weekly_trades.get(key, 0) + 1
        avg_weekly_trades = float(np.mean(list(weekly_trades.values()))) if weekly_trades else 0.0

        buy_trades = [t for t in self.trades if t['type'] == 'BUY']
        sell_trades = [t for t in self.trades if t['type'] == 'SELL']
        stop_loss_trades = [t for t in self.trades if t['type'] == 'STOP_LOSS']

        metrics = {
            '总收益率 (%)': round(float(total_return_pct), 2),
            '年化收益率 (%)': round(float(annual_return * 100.0), 2),
            '年化波动率 (%)': round(float(volatility * 100.0), 2),
            '夏普比率': round(float(sharpe), 2),
            '最大回撤 (%)': round(float(max_drawdown_pct), 2),
            '总交易次数': int(len(self.trades)),
            '买入交易次数': int(len(buy_trades)),
            '卖出交易次数': int(len(sell_trades)),
            '止损次数': int(len(stop_loss_trades)),
            '平均每周交易次数': round(avg_weekly_trades, 1),
            '最终仓位 (%)': round(float(df['position_pct'].iloc[-1] * 100.0), 1),
            '平均得分': round(float(df['score'].mean()), 1) if 'score' in df.columns else 0.0,
            '回测天数': int(days),
        }
        return metrics


class ProfessionalTradingGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("智能量化交易系统 - 专业版")
        self.root.geometry("1200x800")

        self.backtester = SmartPositionV3Backtester()
        self.data: Optional[pd.DataFrame] = None
        self.results: Optional[pd.DataFrame] = None

        self.setup_ui()

    # ===================== UI =====================
    def setup_ui(self) -> None:
        main_frame = ttk.Frame(self.root, padding="15")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        param_frame = ttk.LabelFrame(main_frame, text="交易参数设置", padding="10")
        param_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        ttk.Label(param_frame, text="股票代码:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.symbol_var = tk.StringVar(value="000001.SZ")
        ttk.Entry(param_frame, textvariable=self.symbol_var, width=12).grid(row=0, column=1, sticky=tk.W, pady=5, padx=5)
        ttk.Button(param_frame, text="下载数据", command=self.download_data).grid(row=0, column=2, pady=5, padx=5)

        ttk.Label(param_frame, text="初始资金:").grid(row=0, column=3, sticky=tk.W, pady=5, padx=(20, 5))
        self.capital_var = tk.StringVar(value="100000")
        ttk.Entry(param_frame, textvariable=self.capital_var, width=12).grid(row=0, column=4, sticky=tk.W, pady=5, padx=5)

        ttk.Label(param_frame, text="开始日期:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.start_date_var = tk.StringVar()
        self.start_combo = ttk.Combobox(param_frame, textvariable=self.start_date_var, width=12, state="readonly")
        self.start_combo.grid(row=1, column=1, sticky=tk.W, pady=5, padx=5)

        ttk.Label(param_frame, text="结束日期:").grid(row=1, column=2, sticky=tk.W, pady=5)
        self.end_date_var = tk.StringVar()
        self.end_combo = ttk.Combobox(param_frame, textvariable=self.end_date_var, width=12, state="readonly")
        self.end_combo.grid(row=1, column=3, sticky=tk.W, pady=5, padx=5)

        ttk.Label(param_frame, text="最小交易/周:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.min_trades_var = tk.StringVar(value="0")
        ttk.Entry(param_frame, textvariable=self.min_trades_var, width=8).grid(row=2, column=1, sticky=tk.W, pady=5, padx=5)

        ttk.Label(param_frame, text="最大交易/周:").grid(row=2, column=2, sticky=tk.W, pady=5)
        self.max_trades_var = tk.StringVar(value="3")
        ttk.Entry(param_frame, textvariable=self.max_trades_var, width=8).grid(row=2, column=3, sticky=tk.W, pady=5, padx=5)

        ttk.Label(param_frame, text="手续费率(%):").grid(row=3, column=0, sticky=tk.W, pady=5)
        self.fee_rate_var = tk.StringVar(value="0.05")
        ttk.Entry(param_frame, textvariable=self.fee_rate_var, width=8).grid(row=3, column=1, sticky=tk.W, pady=5, padx=5)

        ttk.Label(param_frame, text="最低手续费:").grid(row=3, column=2, sticky=tk.W, pady=5)
        self.min_fee_var = tk.StringVar(value="5")
        ttk.Entry(param_frame, textvariable=self.min_fee_var, width=8).grid(row=3, column=3, sticky=tk.W, pady=5, padx=5)

        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=1, column=0, columnspan=2, pady=15)
        ttk.Button(button_frame, text="开始回测", command=self.run_backtest).pack(side=tk.LEFT, padx=8)
        ttk.Button(button_frame, text="专业图表", command=self.show_professional_chart).pack(side=tk.LEFT, padx=8)
        ttk.Button(button_frame, text="业绩分析", command=self.show_performance_chart).pack(side=tk.LEFT, padx=8)
        ttk.Button(button_frame, text="交易记录", command=self.show_trades).pack(side=tk.LEFT, padx=8)
        ttk.Button(button_frame, text="保存结果", command=self.save_results).pack(side=tk.LEFT, padx=8)

        result_frame = ttk.LabelFrame(main_frame, text="回测结果", padding="10")
        result_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        self.result_text = tk.Text(result_frame, height=20, width=100, font=('Consolas', 10))
        scrollbar = ttk.Scrollbar(result_frame, orient="vertical", command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=scrollbar.set)
        self.result_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(2, weight=1)
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(0, weight=1)

    # ===================== Actions =====================
    def download_data(self) -> None:
        symbol = self.symbol_var.get().strip()
        if not symbol:
            messagebox.showerror("错误", "请输入股票代码")
            return
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=2 * 365)

            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, f"正在下载 {symbol} 的数据...\n")
            self.root.update()

            data = yf.download(symbol, start=start_date, end=end_date, progress=False)
            if data is None or data.empty:
                messagebox.showerror("错误", f"无法下载 {symbol} 的数据，请检查股票代码")
                return

            # Normalize columns: handle both single-level and MultiIndex from yfinance
            if isinstance(data.columns, pd.MultiIndex):
                # yfinance can return (Field, Ticker). Build a single-level OHLCV DataFrame.
                requested_symbol = self.symbol_var.get().strip()
                ohlcv_fields = ['Open', 'High', 'Low', 'Close', 'Volume']
                out: Dict[str, pd.Series] = {}

                # Iterate expected fields and select the column for our symbol when possible
                for field in ohlcv_fields:
                    if field in data.columns.get_level_values(0):
                        sub = data[field]
                        # sub is Series for single ticker, DataFrame for multiple tickers
                        if isinstance(sub, pd.DataFrame):
                            chosen = None
                            # Try exact match first
                            if requested_symbol in sub.columns:
                                chosen = requested_symbol
                            else:
                                # Try simple case variants
                                candidates = [requested_symbol.upper(), requested_symbol.lower()]
                                for cand in candidates:
                                    if cand in sub.columns:
                                        chosen = cand
                                        break
                            if chosen is None and len(sub.columns) > 0:
                                # Fall back to the first available ticker
                                chosen = sub.columns[0]
                            series = sub[chosen]
                        else:
                            series = sub
                        out[field] = series.astype(float)
                data = pd.DataFrame(out)
            else:
                # Single-level columns: standardize names to title-case
                rename_map: Dict[str, str] = {str(c): str(c).title() for c in data.columns}
                data = data.rename(columns=rename_map)

            self.data = data.copy()
            self.data.index = pd.to_datetime(self.data.index)

            dates = sorted(self.data.index.strftime('%Y-%m-%d').unique())
            self.start_combo['values'] = dates
            self.end_combo['values'] = dates
            if dates:
                self.start_combo.set(dates[0])
                self.end_combo.set(dates[-1])

            self.result_text.insert(tk.END, "数据下载完成！\n")
            self.result_text.insert(tk.END, f"数据范围: {dates[0]} 至 {dates[-1]}\n")
            self.result_text.insert(tk.END, f"总交易日数: {len(self.data)}\n")
            self.result_text.insert(tk.END, f"价格区间: {self.data['Low'].min():.2f} - {self.data['High'].max():.2f}\n\n")

        except Exception as e:
            messagebox.showerror("错误", f"下载数据时出错: {str(e)}")

    def run_backtest(self) -> None:
        if self.data is None or self.data.empty:
            messagebox.showerror("错误", "请先下载数据")
            return
        try:
            initial_capital = float(self.capital_var.get())
            start_date = self.start_date_var.get()
            end_date = self.end_date_var.get()

            # Update parameters
            self.backtester.MIN_TRADES_PER_WEEK = int(self.min_trades_var.get())
            self.backtester.MAX_TRADES_PER_WEEK = int(self.max_trades_var.get())
            self.backtester.FEE_RATE = float(self.fee_rate_var.get()) / 100.0
            self.backtester.MIN_FEE = float(self.min_fee_var.get())

            if not start_date or not end_date:
                messagebox.showerror("错误", "请选择回测日期范围")
                return

            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, "正在执行智能回测...\n")
            self.root.update()

            # Set symbol for optional news
            self.backtester.symbol = self.symbol_var.get().strip()

            def progress_cb(dt: pd.Timestamp, entries: List[Dict]) -> None:
                ds = dt.strftime('%Y-%m-%d')
                self.result_text.insert(tk.END, f"处理日期: {ds}\n")
                if entries:
                    for e in entries[:2]:
                        tag = '匹配' if e.get('matched') else '相关'
                        title = e.get('title', '')
                        self.result_text.insert(tk.END, f"  [{tag}] {title[:60]}...\n")
                self.root.update()

            self.results = self.backtester.backtest(
                self.data, initial_capital=initial_capital,
                start_date=start_date, end_date=end_date,
                progress_cb=progress_cb
            )

            metrics = self.backtester.calculate_performance_metrics()

            self.result_text.insert(tk.END, "\n" + "=" * 60 + "\n")
            self.result_text.insert(tk.END, "回测业绩报告\n")
            self.result_text.insert(tk.END, "=" * 60 + "\n\n")
            for key, value in metrics.items():
                self.result_text.insert(tk.END, f"{key}: {value}\n")

            if self.backtester.trades:
                self.result_text.insert(tk.END, f"\n最近交易记录:\n")
                for trade in self.backtester.trades[-8:]:
                    d = trade['date'] if isinstance(trade['date'], pd.Timestamp) else pd.to_datetime(trade['date'])
                    date_str = d.strftime('%m-%d')
                    self.result_text.insert(
                        tk.END,
                        f"  {date_str} {trade['type']} {trade['price']:.2f} ({trade.get('signal', 'N/A')})\n",
                    )

        except BacktestError as be:
            messagebox.showerror("错误", str(be))
        except Exception as e:
            messagebox.showerror("错误", f"回测过程中出错: {str(e)}")

    def show_professional_chart(self) -> None:
        if self.results is None or self.results.empty:
            messagebox.showerror("错误", "请先运行回测")
            return
        try:
            ohlc_data = self.data[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
            start_date = self.results.index.min()
            end_date = self.results.index.max()
            ohlc_data = ohlc_data.loc[start_date:end_date]

            buy_signals = self.results[(self.results['建仓']) | (self.results['加仓'])]
            sell_signals = self.results[(self.results['平仓']) | (self.results['减仓']) | (self.results['空仓'])]

            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 12), gridspec_kw={'height_ratios': [3, 1, 1]})

            # Candlesticks
            for i in range(len(ohlc_data)):
                open_price = float(ohlc_data['Open'].iloc[i])
                high_price = float(ohlc_data['High'].iloc[i])
                low_price = float(ohlc_data['Low'].iloc[i])
                close_price = float(ohlc_data['Close'].iloc[i])
                color = 'red' if close_price >= open_price else 'green'
                ax1.plot([i, i], [low_price, high_price], color='black', linewidth=1)
                body_height = abs(close_price - open_price)
                body_bottom = min(open_price, close_price)
                if body_height > 0:
                    rect = Rectangle((i - 0.3, body_bottom), 0.6, body_height, facecolor=color, edgecolor='black', alpha=0.8)
                    ax1.add_patch(rect)
                else:
                    ax1.plot([i - 0.3, i + 0.3], [close_price, close_price], color='black', linewidth=2)

            # MA lines from results (propagated)
            ax1.plot(range(len(ohlc_data)), self.results['MA_S'].reindex(ohlc_data.index).ffill(), color='blue', linewidth=1, alpha=0.9, label=f'MA{self.backtester.SHORT}')
            ax1.plot(range(len(ohlc_data)), self.results['MA_M'].reindex(ohlc_data.index).ffill(), color='orange', linewidth=1, alpha=0.9, label=f'MA{self.backtester.MID}')

            # Buy markers
            for idx in buy_signals.index:
                if idx in ohlc_data.index:
                    i = ohlc_data.index.get_loc(idx)
                    low_price = float(ohlc_data.loc[idx, 'Low'])
                    ax1.text(i, low_price * 0.98, '▲', color='green', ha='center', va='top', fontsize=12, fontweight='bold')

            # Sell markers
            for idx in sell_signals.index:
                if idx in ohlc_data.index:
                    i = ohlc_data.index.get_loc(idx)
                    low_price = float(ohlc_data.loc[idx, 'Low'])
                    ax1.text(i, low_price * 0.98, '▼', color='red', ha='center', va='top', fontsize=12, fontweight='bold')

            ax1.set_title(f"{self.symbol_var.get()} - 专业交易图表")
            ax1.set_ylabel('价格')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # X-axis ticks
            n = len(ohlc_data)
            step = max(1, n // 10)
            indices = list(range(0, n, step))
            labels = [ohlc_data.index[i].strftime('%m-%d') for i in indices if i < n]
            ax1.set_xticks(indices)
            ax1.set_xticklabels(labels, rotation=45)

            # Volume
            colors = ['red' if ohlc_data['Close'].iloc[i] >= ohlc_data['Open'].iloc[i] else 'green' for i in range(len(ohlc_data))]
            ax2.bar(range(len(ohlc_data['Volume'])), ohlc_data['Volume'], color=colors, alpha=0.7)
            ax2.set_ylabel('成交量')
            ax2.grid(True, alpha=0.3)
            ax2.set_xticks(indices)
            ax2.set_xticklabels(labels, rotation=45)

            # Score
            if 'score' in self.results.columns:
                scores = self.results['score'].reindex(ohlc_data.index).fillna(0)
                ax3.plot(range(len(scores)), scores, color='blue', linewidth=2, label='策略分数')
                ax3.axhline(y=60, color='orange', linestyle='--', alpha=0.7, label='及格线(60)')
                ax3.axhline(y=80, color='red', linestyle='--', alpha=0.7, label='优秀线(80)')
                ax3.set_ylabel('策略分数')
                ax3.set_xlabel('日期')
                ax3.legend()
                ax3.grid(True, alpha=0.3)
                ax3.set_xticks(indices)
                ax3.set_xticklabels(labels, rotation=45)

            plt.tight_layout()

            def on_click(event):
                if event.inaxes == ax1 and event.xdata is not None:
                    x_index = int(round(event.xdata))
                    if 0 <= x_index < len(ohlc_data):
                        idx = ohlc_data.index[x_index]
                        row = ohlc_data.iloc[x_index]
                        score_val = float(self.results['score'].reindex([idx]).iloc[0]) if idx in self.results.index and 'score' in self.results.columns else 0.0
                        info = (
                            f"日期: {idx.strftime('%Y-%m-%d')}\n"
                            f"开盘: {row['Open']:.2f}\n"
                            f"收盘: {row['Close']:.2f}\n"
                            f"涨跌幅: {((row['Close'] - row['Open']) / max(row['Open'], 1e-12) * 100.0):.2f}%\n"
                            f"成交量: {row['Volume']:,}\n"
                            f"策略分数: {score_val:.1f}"
                        )
                        messagebox.showinfo("当日信息", info)

            fig.canvas.mpl_connect('button_press_event', on_click)
            plt.show()

        except Exception as e:
            messagebox.showerror("错误", f"显示图表时出错: {str(e)}")

    def show_performance_chart(self) -> None:
        if self.results is None or self.results.empty:
            messagebox.showerror("错误", "请先运行回测")
            return
        try:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
            fig.suptitle('回测业绩分析报告')

            ax1.plot(self.results.index, self.results['portfolio_value'], color='blue', linewidth=2, label='策略净值')
            ax1.axhline(y=self.backtester.initial_capital, color='red', linestyle='--', alpha=0.7, label='起始资金')
            ax1.set_title('投资组合净值曲线')
            ax1.set_ylabel('净值')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            ax2.plot(self.results.index, self.results['position_pct'] * 100.0, color='green', linewidth=1, alpha=0.7)
            ax2.set_title('仓位变化')
            ax2.set_ylabel('仓位 (%)')
            ax2.set_ylim(0, 100)
            ax2.grid(True, alpha=0.3)

            cumulative = self.results['portfolio_value'] / max(self.backtester.initial_capital, 1e-12)
            peak = cumulative.cummax()
            drawdown = (cumulative - peak) / peak * 100.0
            ax3.fill_between(self.results.index, drawdown, 0, alpha=0.3, color='red')
            ax3.plot(self.results.index, drawdown, color='red', linewidth=1)
            ax3.set_title('回撤曲线')
            ax3.set_ylabel('回撤 (%)')
            ax3.grid(True, alpha=0.3)

            if 'score' in self.results.columns:
                ax4.hist(self.results['score'].dropna(), bins=20, alpha=0.7, color='purple', edgecolor='black')
                ax4.set_title('策略评分分布')
                ax4.set_xlabel('评分')
                ax4.set_ylabel('频次')
                ax4.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.show()
        except Exception as e:
            messagebox.showerror("错误", f"显示业绩图表时出错: {str(e)}")

    def show_trades(self) -> None:
        if not self.backtester.trades:
            messagebox.showerror("错误", "没有交易记录")
            return

        trade_window = tk.Toplevel(self.root)
        trade_window.title("详细交易记录")
        trade_window.geometry("920x520")

        main_frame = ttk.Frame(trade_window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        columns = ('日期', '类型', '价格', '数量', '金额', '信号', '手续费', '滑点')
        tree = ttk.Treeview(main_frame, columns=columns, show='headings', height=20)
        col_widths = [110, 80, 90, 90, 120, 90, 90, 90]
        for i, col in enumerate(columns):
            tree.heading(col, text=col)
            tree.column(col, width=col_widths[i], anchor='center')

        for t in self.backtester.trades:
            d = t['date'] if isinstance(t['date'], pd.Timestamp) else pd.to_datetime(t['date'])
            tree.insert('', tk.END, values=(
                d.strftime('%Y-%m-%d'), t['type'], f"{t['price']:.2f}", f"{t['shares']:.2f}",
                f"{t['value']:.2f}", t.get('signal', 'N/A'), f"{t['fee']:.2f}", f"{t.get('slippage', 0.0):.2f}"
            ))

        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        stats_frame = ttk.Frame(trade_window)
        stats_frame.pack(fill=tk.X, padx=10, pady=5)

        total_trades = len(self.backtester.trades)
        buy_trades = len([t for t in self.backtester.trades if t['type'] == 'BUY'])
        sell_trades = len([t for t in self.backtester.trades if t['type'] == 'SELL'])
        total_fees = sum([t['fee'] for t in self.backtester.trades])

        ttk.Label(stats_frame, text=f"总交易次数: {total_trades}").pack(side=tk.LEFT, padx=10)
        ttk.Label(stats_frame, text=f"买入次数: {buy_trades}").pack(side=tk.LEFT, padx=10)
        ttk.Label(stats_frame, text=f"卖出次数: {sell_trades}").pack(side=tk.LEFT, padx=10)
        ttk.Label(stats_frame, text=f"总手续费: {total_fees:.2f}").pack(side=tk.LEFT, padx=10)

    def save_results(self) -> None:
        if self.results is None or self.results.empty:
            messagebox.showerror("错误", "没有可保存的结果")
            return
        try:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            symbol = self.symbol_var.get().strip().replace('/', '_')

            results_file = f"backtest_results_{symbol}_{timestamp}.csv"
            self.results.to_csv(results_file)

            trades_file = None
            if self.backtester.trades:
                trades_df = pd.DataFrame(self.backtester.trades)
                trades_file = f"trades_{symbol}_{timestamp}.csv"
                trades_df.to_csv(trades_file, index=False)

            msg = f"结果已保存！\n回测结果: {results_file}"
            if trades_file:
                msg += f"\n交易记录: {trades_file}"
            messagebox.showinfo("成功", msg)
        except Exception as e:
            messagebox.showerror("错误", f"保存文件时出错: {str(e)}")


def main() -> None:
    root = tk.Tk()
    app = ProfessionalTradingGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
