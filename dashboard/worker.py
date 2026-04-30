#!/usr/bin/env python3
"""
Standalone analysis worker — runs outside Flask so crashes don't kill the server.
Reads from /tmp/analysis_request.json, writes results to /tmp/analysis_result.json
"""

import os
import sys
import json
import traceback
from datetime import datetime, timedelta

KRONOS_DIR = os.path.expanduser("~/trading-bot/Kronos")
TRADINGAGENTS_DIR = os.path.expanduser("~/trading-bot/TradingAgents")
DATA_DIR = os.path.expanduser("~/trading-bot/data")
RESULTS_DIR = os.path.expanduser("~/trading-bot/results")
TRADE_LOG = os.path.join(RESULTS_DIR, "paper_trades.json")

sys.path.insert(0, KRONOS_DIR)
sys.path.insert(0, TRADINGAGENTS_DIR)

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_xiaomi_key():
    auth_path = os.path.expanduser("~/.hermes/auth.json")
    if os.path.exists(auth_path):
        with open(auth_path) as f:
            data = json.load(f)
        creds = data.get("credential_pool", {}).get("xiaomi", [])
        if creds:
            return creds[0].get("access_token")
    return None


def write_status(ticker, status_data):
    """Write status to a temp file so Flask can read it."""
    path = f"/tmp/analysis_{ticker.replace('-', '_')}.json"
    with open(path, "w") as f:
        json.dump(status_data, f)


def run_kronos(ticker):
    import pandas as pd
    import yfinance as yf
    from model import Kronos, KronosTokenizer, KronosPredictor

    coin = yf.Ticker(ticker)
    hist = coin.history(period="90d", interval="1d").reset_index()
    hist = hist.rename(columns={
        "Date": "timestamps", "Open": "open", "High": "high",
        "Low": "low", "Close": "close", "Volume": "volume",
    })
    hist["amount"] = hist["close"] * hist["volume"]

    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)

    lookback = min(len(hist), 400)
    x_df = hist.loc[:lookback - 1, ["open", "high", "low", "close", "volume", "amount"]]
    x_ts = hist.loc[:lookback - 1, "timestamps"]
    last_ts = x_ts.iloc[-1]
    pred_len = 7
    y_ts = pd.Series([last_ts + timedelta(days=i + 1) for i in range(pred_len)])

    pred_df = predictor.predict(
        df=x_df, x_timestamp=x_ts, y_timestamp=y_ts,
        pred_len=pred_len, T=1.0, top_p=0.9, sample_count=1, verbose=False,
    )

    last_close = float(hist["close"].iloc[-1])
    predictions = []
    for i, (_, row) in enumerate(pred_df.iterrows()):
        predictions.append({
            "day": i + 1,
            "close": round(float(row["close"]), 2),
            "high": round(float(row["high"]), 2),
            "low": round(float(row["low"]), 2),
        })

    pred_end = float(pred_df["close"].iloc[-1])
    change_pct = ((pred_end - last_close) / last_close) * 100

    return {
        "last_close": round(last_close, 2),
        "predictions": predictions,
        "predicted_7d": round(pred_end, 2),
        "change_pct": round(change_pct, 2),
        "direction": "BULLISH" if change_pct > 0 else "BEARISH",
    }


def run_trading_agents(ticker, kronos_context=None):
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    os.environ["XIAOMI_API_KEY"] = load_xiaomi_key()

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

    ta = TradingAgentsGraph(
        selected_analysts=["market", "news"],
        debug=False,
        config=config,
    )

    trade_date = datetime.now().strftime("%Y-%m-%d")

    if kronos_context:
        kronos_msg = (
            f"{ticker}\n\n"
            f"=== KRONOS AI CHART PREDICTION (use as additional context) ===\n"
            f"Direction: {kronos_context['direction']} ({kronos_context['change_pct']:+.2f}% in 7 days)\n"
            f"Current Price: ${kronos_context['last_close']:,.2f}\n"
            f"Predicted 7-day Price: ${kronos_context['predicted_7d']:,.2f}\n"
            f"Day-by-day predictions:\n"
        )
        for p in kronos_context.get("predictions", []):
            kronos_msg += f"  Day +{p['day']}: ${p['close']:,.2f} (H: ${p['high']:,.2f}, L: ${p['low']:,.2f})\n"
        kronos_msg += (
            f"\nKronos is a foundation model trained on 12 billion candlestick records from 45 exchanges. "
            f"It predicts based on chart pattern recognition. Factor this into your analysis.\n"
            f"=== END KRONOS PREDICTION ===\n"
        )

        past_context = ta.memory_log.get_past_context(ticker)
        init_state = ta.propagator.create_initial_state(ticker, trade_date, past_context=past_context)
        init_state["messages"] = [("human", kronos_msg)]
        args = ta.propagator.get_graph_args()

        final_state = ta.graph.invoke(init_state, **args)
        ta.ticker = ticker
        ta.curr_state = final_state
        ta._log_state(trade_date, final_state)
        ta.memory_log.store_decision(
            ticker=ticker, trade_date=trade_date,
            final_trade_decision=final_state["final_trade_decision"],
        )
        signal = ta.signal_processor.process_signal(final_state["final_trade_decision"])
    else:
        final_state, signal = ta.propagate(ticker, trade_date)

    inv_debate = final_state.get("investment_debate_state", {})
    risk_debate = final_state.get("risk_debate_state", {})

    return {
        "signal": signal,
        "market_report": str(final_state.get("market_report", "")),
        "news_report": str(final_state.get("news_report", "")),
        "sentiment_report": str(final_state.get("sentiment_report", "")),
        "fundamentals_report": str(final_state.get("fundamentals_report", "")),
        "investment_debate": str(inv_debate.get("history", "")),
        "risk_debate": str(risk_debate.get("history", "")),
        "investment_plan": str(final_state.get("investment_plan", "")),
        "trader_plan": str(final_state.get("trader_investment_plan", "")),
        "final_decision": str(final_state.get("final_trade_decision", "")),
        "kronos_used": kronos_context is not None,
    }


def log_trade(ticker, kronos_result, ta_result):
    COINS = {
        "BTC-USD": {"name": "Bitcoin", "symbol": "BTC", "emoji": "₿"},
        "ETH-USD": {"name": "Ethereum", "symbol": "ETH", "emoji": "Ξ"},
        "SOL-USD": {"name": "Solana", "symbol": "SOL", "emoji": "◎"},
        "XRP-USD": {"name": "Ripple", "symbol": "XRP", "emoji": "✕"},
        "DOGE-USD": {"name": "Dogecoin", "symbol": "DOGE", "emoji": "Ð"},
        "ADA-USD": {"name": "Cardano", "symbol": "ADA", "emoji": "₳"},
        "AVAX-USD": {"name": "Avalanche", "symbol": "AVAX", "emoji": "▲"},
        "LINK-USD": {"name": "Chainlink", "symbol": "LINK", "emoji": "⬡"},
    }
    trade = {
        "timestamp": datetime.now().isoformat(),
        "ticker": ticker,
        "coin_info": COINS.get(ticker, {"name": ticker, "symbol": ticker, "emoji": "?"}),
        "kronos": kronos_result,
        "trading_agents": {
            "signal": ta_result.get("signal", "UNKNOWN"),
            "final_decision": ta_result.get("final_decision", ""),
            "market_report": ta_result.get("market_report", ""),
            "news_report": ta_result.get("news_report", ""),
            "investment_plan": ta_result.get("investment_plan", ""),
            "trader_plan": ta_result.get("trader_plan", ""),
            "investment_debate": ta_result.get("investment_debate", ""),
            "risk_debate": ta_result.get("risk_debate", ""),
            "kronos_used": ta_result.get("kronos_used", False),
        },
    }
    trades = []
    if os.path.exists(TRADE_LOG):
        with open(TRADE_LOG) as f:
            trades = json.load(f)
    trades.append(trade)
    with open(TRADE_LOG, "w") as f:
        json.dump(trades, f, indent=2)
    return trade


def main():
    # Read request
    req_path = "/tmp/analysis_request.json"
    if not os.path.exists(req_path):
        print("No request file found")
        return

    with open(req_path) as f:
        req = json.load(f)

    ticker = req.get("ticker", "BTC-USD")
    os.remove(req_path)

    print(f"[WORKER] Starting analysis for {ticker}")

    try:
        # Step 1: Kronos
        print(f"[WORKER] Running Kronos...")
        write_status(ticker, {"status": "running", "step": "kronos"})
        kronos_result = run_kronos(ticker)
        print(f"[WORKER] Kronos: {kronos_result['direction']} ({kronos_result['change_pct']:+.2f}%)")

        # Step 2: TradingAgents
        print(f"[WORKER] Running TradingAgents...")
        write_status(ticker, {"status": "running", "step": "agents", "kronos": kronos_result})
        ta_result = run_trading_agents(ticker, kronos_context=kronos_result)
        print(f"[WORKER] Signal: {ta_result['signal']}")

        # Step 3: Log
        trade = log_trade(ticker, kronos_result, ta_result)

        result = {
            "status": "done",
            "timestamp": datetime.now().isoformat(),
            "kronos": kronos_result,
            "trading_agents": ta_result,
            "trade": trade,
        }
        write_status(ticker, result)
        print(f"[WORKER] Complete!")

    except Exception as e:
        print(f"[WORKER] ERROR: {e}")
        traceback.print_exc()
        write_status(ticker, {
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc(),
        })


if __name__ == "__main__":
    main()
