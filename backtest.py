#!/usr/bin/env python3
"""
Kronos Backtester — Tests if chart predictions are actually accurate.

Runs Kronos on historical BTC data day-by-day, records predictions vs actuals,
calculates accuracy metrics, and simulates a trading strategy.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from pathlib import Path

KRONOS_DIR = os.path.expanduser("~/trading-bot/Kronos")
sys.path.insert(0, KRONOS_DIR)

RESULTS_DIR = os.path.expanduser("~/trading-bot/results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def fetch_historical_data(ticker="BTC-USD", period="2y"):
    """Fetch historical daily data."""
    coin = yf.Ticker(ticker)
    hist = coin.history(period=period, interval="1d").reset_index()
    hist = hist.rename(columns={
        "Date": "timestamps", "Open": "open", "High": "high",
        "Low": "low", "Close": "close", "Volume": "volume",
    })
    hist["amount"] = hist["close"] * hist["volume"]
    hist["timestamps"] = pd.to_datetime(hist["timestamps"])
    return hist


def calc_rsi(prices, period=14):
    """Calculate RSI."""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def calc_macd(prices, fast=12, slow=26, signal=9):
    """Calculate MACD."""
    ema_fast = prices.ewm(span=fast).mean()
    ema_slow = prices.ewm(span=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def calc_bollinger(prices, period=20, std_dev=2):
    """Calculate Bollinger Bands."""
    sma = prices.rolling(window=period).mean()
    std = prices.rolling(window=period).std()
    upper = sma + (std_dev * std)
    lower = sma - (std_dev * std)
    return upper, sma, lower


def run_kronos_prediction(df, lookback=60, pred_len=7):
    """Run Kronos prediction on a slice of data."""
    from model import Kronos, KronosTokenizer, KronosPredictor

    # Load model (cached after first call)
    if not hasattr(run_kronos_prediction, "_predictor"):
        tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
        model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
        run_kronos_prediction._predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)

    predictor = run_kronos_prediction._predictor

    x_df = df[["open", "high", "low", "close", "volume", "amount"]].copy()
    x_ts = df["timestamps"]

    # Generate future timestamps
    last_ts = x_ts.iloc[-1]
    y_ts = pd.Series([last_ts + timedelta(days=i + 1) for i in range(pred_len)])

    try:
        pred_df = predictor.predict(
            df=x_df, x_timestamp=x_ts, y_timestamp=y_ts,
            pred_len=pred_len, T=0.3, top_p=0.8, sample_count=5, verbose=False,
        )

        last_close = float(df["close"].iloc[-1])
        pred_end = float(pred_df["close"].iloc[-1])
        change_pct = ((pred_end - last_close) / last_close) * 100

        return {
            "last_close": round(last_close, 2),
            "predicted_7d": round(pred_end, 2),
            "change_pct": round(change_pct, 2),
            "direction": "BULLISH" if change_pct > 0 else "BEARISH",
            "predictions": pred_df.to_dict(),
        }
    except Exception as e:
        return {"error": str(e)}


def get_technical_signals(prices, idx):
    """Get technical indicator signals at a specific index."""
    rsi = calc_rsi(prices)
    macd_line, signal_line, histogram = calc_macd(prices)
    bb_upper, bb_mid, bb_lower = calc_bollinger(prices)

    if idx < 30:  # Need enough data
        return None

    current_rsi = rsi.iloc[idx]
    current_macd = histogram.iloc[idx]
    prev_macd = histogram.iloc[idx - 1] if idx > 0 else 0
    current_price = prices.iloc[idx]
    current_bb_upper = bb_upper.iloc[idx]
    current_bb_lower = bb_lower.iloc[idx]

    signals = {
        "rsi": round(current_rsi, 2),
        "macd_histogram": round(current_macd, 2),
        "bb_position": "upper" if current_price > current_bb_upper else "lower" if current_price < current_bb_lower else "middle",
    }

    # Generate signal
    score = 0

    # RSI signals
    if current_rsi < 30:
        score += 2  # Oversold = buy
    elif current_rsi < 40:
        score += 1
    elif current_rsi > 70:
        score -= 2  # Overbought = sell
    elif current_rsi > 60:
        score -= 1

    # MACD signals
    if current_macd > 0 and prev_macd <= 0:
        score += 2  # Bullish crossover
    elif current_macd < 0 and prev_macd >= 0:
        score -= 2  # Bearish crossover
    elif current_macd > 0:
        score += 1
    elif current_macd < 0:
        score -= 1

    # Bollinger signals
    if current_price < current_bb_lower:
        score += 1  # Below lower band = oversold
    elif current_price > current_bb_upper:
        score -= 1  # Above upper band = overbought

    if score >= 2:
        signals["signal"] = "BUY"
    elif score <= -2:
        signals["signal"] = "SELL"
    else:
        signals["signal"] = "HOLD"

    signals["score"] = score
    return signals


def run_backtest(ticker="BTC-USD", backtest_days=180, lookback=60, pred_len=7):
    """Run full backtest."""
    print(f"📊 Fetching historical data for {ticker}...")
    hist = fetch_historical_data(ticker, period="2y")
    print(f"   Got {len(hist)} daily candles")

    # Calculate technical indicators for entire dataset
    prices = hist["close"]
    rsi = calc_rsi(prices)
    macd_line, signal_line, macd_hist = calc_macd(prices)
    bb_upper, bb_mid, bb_lower = calc_bollinger(prices)

    # Run backtest
    results = []
    start_idx = max(lookback, 200)  # Need enough history for indicators
    end_idx = len(hist) - pred_len  # Need room for actual future

    actual_backtest_days = min(backtest_days, end_idx - start_idx)
    print(f"🔬 Backtesting {actual_backtest_days} days...")
    print(f"   Lookback: {lookback} days, Prediction: {pred_len} days")
    print()

    for i, offset in enumerate(range(start_idx, start_idx + actual_backtest_days)):
        # Get context window
        ctx_start = max(0, offset - lookback)
        ctx_df = hist.iloc[ctx_start:offset + 1].copy()

        # Kronos prediction
        kronos = run_kronos_prediction(ctx_df, lookback=lookback, pred_len=pred_len)

        # Technical signals
        tech = get_technical_signals(prices, offset)

        # Actual future price
        actual_future = hist.iloc[offset + 1:offset + 1 + pred_len]
        if len(actual_future) < pred_len:
            continue

        actual_close_now = float(hist["close"].iloc[offset])
        actual_close_future = float(actual_future["close"].iloc[-1])
        actual_change = ((actual_close_future - actual_close_now) / actual_close_now) * 100

        # Determine combined signal
        kronos_signal = kronos.get("direction", "HOLD") if "error" not in kronos else "HOLD"
        tech_signal = tech.get("signal", "HOLD") if tech else "HOLD"

        # Combined signal: both must agree
        if kronos_signal == "BULLISH" and tech_signal == "BUY":
            combined = "BUY"
        elif kronos_signal == "BEARISH" and tech_signal == "SELL":
            combined = "SELL"
        else:
            combined = "HOLD"

        result = {
            "date": str(hist["timestamps"].iloc[offset].date()),
            "price": actual_close_now,
            "kronos_direction": kronos_signal,
            "kronos_change_pct": kronos.get("change_pct", 0),
            "tech_signal": tech_signal,
            "tech_rsi": tech.get("rsi", 0) if tech else 0,
            "tech_score": tech.get("score", 0) if tech else 0,
            "combined_signal": combined,
            "actual_change_pct": round(actual_change, 2),
            "actual_direction": "BULLISH" if actual_change > 0 else "BEARISH",
        }
        results.append(result)

        # Progress
        if (i + 1) % 10 == 0 or i == actual_backtest_days - 1:
            print(f"   Day {i+1}/{actual_backtest_days}: {result['date']} | "
                  f"Kronos: {kronos_signal} ({kronos.get('change_pct',0):+.1f}%) | "
                  f"Tech: {tech_signal} | "
                  f"Combined: {combined} | "
                  f"Actual: {actual_change:+.1f}%")

    return results


def calculate_metrics(results):
    """Calculate backtest performance metrics."""
    if not results:
        return {}

    df = pd.DataFrame(results)

    # 1. Kronos Direction Accuracy
    kronos_correct = sum(1 for r in results if r["kronos_direction"] == r["actual_direction"])
    kronos_accuracy = kronos_correct / len(results) * 100

    # 2. Kronos Prediction Error
    kronos_errors = [abs(r["kronos_change_pct"] - r["actual_change_pct"]) for r in results]
    avg_kronos_error = np.mean(kronos_errors)

    # 3. Technical Signal Performance
    tech_trades = [r for r in results if r["tech_signal"] != "HOLD"]
    tech_wins = sum(1 for r in tech_trades if
        (r["tech_signal"] == "BUY" and r["actual_change_pct"] > 0) or
        (r["tech_signal"] == "SELL" and r["actual_change_pct"] < 0))
    tech_win_rate = (tech_wins / len(tech_trades) * 100) if tech_trades else 0

    # 4. Combined Signal Performance
    combined_trades = [r for r in results if r["combined_signal"] != "HOLD"]
    combined_wins = sum(1 for r in combined_trades if
        (r["combined_signal"] == "BUY" and r["actual_change_pct"] > 0) or
        (r["combined_signal"] == "SELL" and r["actual_change_pct"] < 0))
    combined_win_rate = (combined_wins / len(combined_trades) * 100) if combined_trades else 0

    # 5. Simulate Trading Strategy
    # Starting capital: $10,000
    # Position size: 100% on BUY/SELL signals, cash on HOLD
    capital = 10000
    peak_capital = capital
    max_drawdown = 0
    trades_pnl = []

    for r in results:
        if r["combined_signal"] == "BUY":
            pnl = capital * (r["actual_change_pct"] / 100)
            capital += pnl
            trades_pnl.append(pnl)
        elif r["combined_signal"] == "SELL":
            pnl = capital * (-r["actual_change_pct"] / 100)
            capital += pnl
            trades_pnl.append(pnl)

        peak_capital = max(peak_capital, capital)
        drawdown = (peak_capital - capital) / peak_capital * 100
        max_drawdown = max(max_drawdown, drawdown)

    total_return = ((capital - 10000) / 10000) * 100

    # 6. Buy & Hold comparison
    first_price = results[0]["price"]
    last_price = results[-1]["price"]
    buy_hold_return = ((last_price - first_price) / first_price) * 100

    # 7. Profit Factor
    gross_profit = sum(p for p in trades_pnl if p > 0)
    gross_loss = abs(sum(p for p in trades_pnl if p < 0))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float('inf')

    # 8. Average win/loss
    wins = [p for p in trades_pnl if p > 0]
    losses = [p for p in trades_pnl if p < 0]
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0

    metrics = {
        "total_days": len(results),
        "kronos_direction_accuracy": round(kronos_accuracy, 1),
        "kronos_avg_prediction_error": round(avg_kronos_error, 2),
        "tech_signals_total": len(tech_trades),
        "tech_win_rate": round(tech_win_rate, 1),
        "combined_signals_total": len(combined_trades),
        "combined_win_rate": round(combined_win_rate, 1),
        "starting_capital": 10000,
        "final_capital": round(capital, 2),
        "total_return_pct": round(total_return, 2),
        "buy_hold_return_pct": round(buy_hold_return, 2),
        "alpha": round(total_return - buy_hold_return, 2),
        "max_drawdown_pct": round(max_drawdown, 2),
        "profit_factor": round(profit_factor, 2),
        "total_trades": len(combined_trades),
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "win_loss_ratio": round(abs(avg_win / avg_loss), 2) if avg_loss != 0 else 0,
    }

    return metrics


def print_report(metrics, results):
    """Print a formatted backtest report."""
    print()
    print("=" * 60)
    print("📊 BACKTEST REPORT")
    print("=" * 60)
    print()

    print(f"📅 Period: {results[0]['date']} → {results[-1]['date']}")
    print(f"📈 Asset: BTC-USD")
    print(f"⏱️  Prediction window: 7 days")
    print()

    print("─── KRONOS PREDICTION ACCURACY ───")
    print(f"  Direction accuracy:  {metrics['kronos_direction_accuracy']}%")
    print(f"  Avg prediction error: {metrics['kronos_avg_prediction_error']}%")
    print()

    print("─── TECHNICAL INDICATOR SIGNALS ───")
    print(f"  Total signals:  {metrics['tech_signals_total']}")
    print(f"  Win rate:       {metrics['tech_win_rate']}%")
    print()

    print("─── COMBINED SIGNALS (Kronos + Tech) ───")
    print(f"  Total trades:   {metrics['combined_signals_total']}")
    print(f"  Win rate:       {metrics['combined_win_rate']}%")
    print()

    print("─── TRADING PERFORMANCE ───")
    print(f"  Starting capital:  ${metrics['starting_capital']:,.2f}")
    print(f"  Final capital:     ${metrics['final_capital']:,.2f}")
    print(f"  Total return:      {metrics['total_return_pct']:+.2f}%")
    print(f"  Buy & Hold return: {metrics['buy_hold_return_pct']:+.2f}%")
    print(f"  Alpha:             {metrics['alpha']:+.2f}%")
    print(f"  Max drawdown:      {metrics['max_drawdown_pct']:.2f}%")
    print(f"  Profit factor:     {metrics['profit_factor']:.2f}")
    print()

    print("─── TRADE STATISTICS ───")
    print(f"  Winning trades:  {metrics['winning_trades']}")
    print(f"  Losing trades:   {metrics['losing_trades']}")
    print(f"  Avg win:         ${metrics['avg_win']:.2f}")
    print(f"  Avg loss:        ${metrics['avg_loss']:.2f}")
    print(f"  Win/Loss ratio:  {metrics['win_loss_ratio']:.2f}")
    print()

    # Verdict
    print("─── VERDICT ───")
    if metrics['combined_win_rate'] > 55 and metrics['alpha'] > 0:
        print("  ✅ The strategy shows promise. Win rate >55% and positive alpha.")
    elif metrics['combined_win_rate'] > 50:
        print("  ⚠️  Marginally profitable. Win rate >50% but needs more data.")
    else:
        print("  ❌ The strategy does NOT beat random. Do not use for real trading.")

    if metrics['kronos_direction_accuracy'] > 55:
        print(f"  ✅ Kronos direction accuracy ({metrics['kronos_direction_accuracy']}%) is above chance.")
    else:
        print(f"  ❌ Kronos direction accuracy ({metrics['kronos_direction_accuracy']}%) is no better than a coin flip.")

    print("=" * 60)

    return metrics


def save_results(results, metrics):
    """Save backtest results to file."""
    output = {
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics,
        "daily_results": results,
    }
    path = os.path.join(RESULTS_DIR, "backtest_results.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n💾 Results saved to {path}")
    return path


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Kronos Backtester")
    parser.add_argument("--days", type=int, default=180, help="Days to backtest")
    parser.add_argument("--lookback", type=int, default=60, help="Lookback window")
    parser.add_argument("--pred-len", type=int, default=7, help="Prediction length")
    parser.add_argument("--ticker", default="BTC-USD", help="Ticker symbol")
    args = parser.parse_args()

    results = run_backtest(
        ticker=args.ticker,
        backtest_days=args.days,
        lookback=args.lookback,
        pred_len=args.pred_len,
    )

    metrics = calculate_metrics(results)
    print_report(metrics, results)
    save_results(results, metrics)


if __name__ == "__main__":
    main()
