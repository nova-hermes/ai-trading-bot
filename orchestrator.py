#!/usr/bin/env python3
"""
AI Trading Bot Orchestrator
Pipeline: Kronos (chart prediction) → TradingAgents (multi-agent decision) → Paper Trade

Flow:
1. Fetch BTC-USDT OHLCV data (yfinance, free)
2. Kronos predicts future price movement from candlestick patterns
3. TradingAgents runs multi-agent debate (analysts, researchers, risk managers)
4. Final decision logged as paper trade with P&L tracking
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

# Paths
KRONOS_DIR = os.path.expanduser("~/trading-bot/Kronos")
TRADINGAGENTS_DIR = os.path.expanduser("~/trading-bot/TradingAgents")
DATA_DIR = os.path.expanduser("~/trading-bot/data")
RESULTS_DIR = os.path.expanduser("~/trading-bot/results")

sys.path.insert(0, KRONOS_DIR)
sys.path.insert(0, TRADINGAGENTS_DIR)

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_xiaomi_key():
    """Load Xiaomi API key from hermes auth.json."""
    import json
    auth_path = os.path.expanduser("~/.hermes/auth.json")
    if os.path.exists(auth_path):
        with open(auth_path) as f:
            data = json.load(f)
        creds = data.get("credential_pool", {}).get("xiaomi", [])
        if creds:
            return creds[0].get("access_token")
    # Fallback to .env
    env_path = os.path.expanduser("~/.hermes/.env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                if line.strip().startswith("XIAOMI_API_KEY="):
                    return line.strip().split("=", 1)[1]
    return None


def fetch_btc_data(period="60d", interval="1d"):
    """Fetch BTC-USD OHLCV data from yfinance."""
    import yfinance as yf
    btc = yf.Ticker("BTC-USD")
    hist = btc.history(period=period, interval=interval)
    hist = hist.reset_index()
    # Rename columns to match Kronos format
    hist = hist.rename(columns={
        "Date": "timestamps",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    })
    # Add amount column (close * volume as approximation)
    hist["amount"] = hist["close"] * hist["volume"]
    return hist


def run_kronos_prediction(df, pred_len=7):
    """Run Kronos model to predict future price movement."""
    from model import Kronos, KronosTokenizer, KronosPredictor

    print("📊 Loading Kronos model...")
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)

    # Prepare data
    df = df.copy()
    df["timestamps"] = pd.to_datetime(df["timestamps"])

    lookback = min(len(df), 400)
    x_df = df.loc[:lookback - 1, ["open", "high", "low", "close", "volume", "amount"]]
    x_timestamp = df.loc[:lookback - 1, "timestamps"]

    # Generate future timestamps (daily)
    last_ts = x_timestamp.iloc[-1]
    y_timestamp = pd.Series([last_ts + timedelta(days=i+1) for i in range(pred_len)])

    print(f"🔮 Predicting next {pred_len} days from {lookback} candles...")
    pred_df = predictor.predict(
        df=x_df,
        x_timestamp=x_timestamp,
        y_timestamp=y_timestamp,
        pred_len=pred_len,
        T=1.0,
        top_p=0.9,
        sample_count=1,
        verbose=False,
    )

    # Extract prediction summary
    last_close = float(df["close"].iloc[-1])
    pred_close_start = float(pred_df["close"].iloc[0])
    pred_close_end = float(pred_df["close"].iloc[-1])
    pred_change = ((pred_close_end - last_close) / last_close) * 100

    summary = {
        "last_close": last_close,
        "predicted_close_1d": pred_close_start,
        "predicted_close_7d": pred_close_end,
        "predicted_change_pct": round(pred_change, 2),
        "prediction_direction": "BULLISH" if pred_change > 0 else "BEARISH",
        "raw_predictions": pred_df.to_dict(),
    }

    print(f"📈 Kronos Prediction: {summary['prediction_direction']} ({pred_change:+.2f}% in {pred_len}d)")
    print(f"   Current: ${last_close:,.2f} → Predicted 7d: ${pred_close_end:,.2f}")

    return summary


def run_trading_agents(ticker="BTC-USD", trade_date=None):
    """Run TradingAgents multi-agent analysis."""
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    if trade_date is None:
        trade_date = datetime.now().strftime("%Y-%m-%d")

    # Load Xiaomi API key
    xiaomi_key = load_xiaomi_key()
    if not xiaomi_key:
        print("❌ No Xiaomi API key found!")
        return None

    # Configure for Xiaomi API (OpenAI-compatible)
    config = {
        "llm_provider": "xiaomi",
        "deep_think_llm": "mimo-v2.5-pro",
        "quick_think_llm": "mimo-v2.5",
        "data_cache_dir": os.path.join(DATA_DIR, "cache"),
        "results_dir": RESULTS_DIR,
        "memory_log_path": os.path.join(RESULTS_DIR, "memory.md"),
        "max_debate_rounds": 1,
        "max_risk_discuss_rounds": 1,
        "output_language": "English",
        "data_vendors": {
            "core_stock_apis": "yfinance",
            "technical_indicators": "yfinance",
            "fundamental_data": "yfinance",
            "news_data": "yfinance",
        },
    }

    # Set API key in environment
    os.environ["XIAOMI_API_KEY"] = xiaomi_key

    print(f"🤖 Running TradingAgents multi-agent analysis on {ticker}...")
    print(f"   Using Xiaomi mimo-v2.5-pro as LLM brain")

    ta = TradingAgentsGraph(
        selected_analysts=["market", "news"],
        debug=False,
        config=config,
    )

    final_state, signal = ta.propagate(ticker, trade_date)

    result = {
        "ticker": ticker,
        "date": trade_date,
        "signal": signal,
        "market_report": final_state.get("market_report", ""),
        "news_report": final_state.get("news_report", ""),
        "investment_plan": final_state.get("investment_plan", ""),
        "final_decision": final_state.get("final_trade_decision", ""),
    }

    print(f"🎯 TradingAgents Decision: {signal}")
    return result


def log_paper_trade(kronos_result, ta_result, trade_log_path=None):
    """Log the combined decision as a paper trade."""
    if trade_log_path is None:
        trade_log_path = os.path.join(RESULTS_DIR, "paper_trades.json")

    trade = {
        "timestamp": datetime.now().isoformat(),
        "ticker": "BTC-USD",
        "kronos": {
            "direction": kronos_result["prediction_direction"],
            "change_pct": kronos_result["predicted_change_pct"],
            "predicted_7d": kronos_result["predicted_close_7d"],
        },
        "trading_agents": {
            "signal": ta_result["signal"] if ta_result else "UNKNOWN",
            "decision": ta_result["final_decision"][:500] if ta_result else "N/A",
        },
    }

    # Load existing trades
    trades = []
    if os.path.exists(trade_log_path):
        with open(trade_log_path) as f:
            trades = json.load(f)

    trades.append(trade)

    with open(trade_log_path, "w") as f:
        json.dump(trades, f, indent=2)

    print(f"💾 Paper trade logged to {trade_log_path}")
    return trade


def main():
    """Run the full pipeline."""
    print("=" * 60)
    print("🚀 AI TRADING BOT — Full Pipeline")
    print("=" * 60)
    print()

    # Step 1: Fetch data
    print("📥 Step 1: Fetching BTC-USD data...")
    df = fetch_btc_data(period="60d", interval="1d")
    print(f"   Got {len(df)} daily candles")
    print()

    # Step 2: Kronos prediction
    print("🔮 Step 2: Kronos chart prediction...")
    kronos_result = run_kronos_prediction(df, pred_len=7)
    print()

    # Step 3: TradingAgents decision
    print("🤖 Step 3: TradingAgents multi-agent debate...")
    trade_date = datetime.now().strftime("%Y-%m-%d")
    ta_result = run_trading_agents("BTC-USD", trade_date)
    print()

    # Step 4: Log paper trade
    print("📝 Step 4: Logging paper trade...")
    trade = log_paper_trade(kronos_result, ta_result)
    print()

    # Summary
    print("=" * 60)
    print("📊 PIPELINE SUMMARY")
    print("=" * 60)
    print(f"Kronos:  {kronos_result['prediction_direction']} ({kronos_result['predicted_change_pct']:+.2f}%)")
    if ta_result:
        print(f"Agents:  {ta_result['signal']}")
        print(f"Decision: {ta_result['final_decision'][:200]}...")
    print()
    print("⚠️  This is PAPER TRADING only — no real money at risk.")
    print("=" * 60)


if __name__ == "__main__":
    main()
