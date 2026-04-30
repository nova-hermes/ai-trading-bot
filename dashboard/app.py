#!/usr/bin/env python3
"""
Trading Bot Dashboard — Flask Backend
Runs analysis in a separate subprocess so crashes don't kill the server.
"""

import os
import sys
import json
import subprocess
from datetime import datetime
from flask import Flask, jsonify, request, render_template

app = Flask(__name__)

RESULTS_DIR = os.path.expanduser("~/trading-bot/results")
TRADE_LOG = os.path.join(RESULTS_DIR, "paper_trades.json")
DATA_DIR = os.path.expanduser("~/trading-bot/data")
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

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


def get_price_history(ticker, period="90d", interval="1d"):
    import yfinance as yf
    coin = yf.Ticker(ticker)
    hist = coin.history(period=period, interval=interval).reset_index()
    hist["Date"] = hist["Date"].dt.strftime("%Y-%m-%d")
    records = []
    for _, row in hist.iterrows():
        records.append({
            "date": row["Date"],
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": int(row["Volume"]),
        })
    return records


def get_analysis_status(ticker):
    """Read analysis status from worker's temp file."""
    path = f"/tmp/analysis_{ticker.replace('-', '_')}.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# ── Routes ──────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/coins")
def api_coins():
    return jsonify(COINS)


@app.route("/api/history/<ticker>")
def api_history(ticker):
    period = request.args.get("period", "90d")
    try:
        data = get_price_history(ticker, period=period)
        return jsonify({"ticker": ticker, "data": data})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/analyze/<ticker>", methods=["POST"])
def api_analyze(ticker):
    # Check if already running
    status = get_analysis_status(ticker)
    if status and status.get("status") == "running":
        return jsonify({"error": "Analysis already running. Wait for it to finish."}), 409

    # Write request file for worker
    req_path = "/tmp/analysis_request.json"
    with open(req_path, "w") as f:
        json.dump({"ticker": ticker}, f)

    # Write initial status
    status_path = f"/tmp/analysis_{ticker.replace('-', '_')}.json"
    with open(status_path, "w") as f:
        json.dump({"status": "running", "step": "starting"}, f)

    # Start worker as separate process (survives Flask crashes)
    subprocess.Popen(
        [sys.executable, WORKER],
        stdout=open("/tmp/worker.log", "a"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    return jsonify({"status": "started", "ticker": ticker})


@app.route("/api/status/<ticker>")
def api_status(ticker):
    status = get_analysis_status(ticker)
    if status:
        return jsonify(status)
    return jsonify({"status": "idle", "ticker": ticker})


@app.route("/api/status")
def api_status_all():
    # Check all known tickers for running analyses
    results = {}
    for ticker in COINS:
        s = get_analysis_status(ticker)
        if s:
            results[ticker] = s
    running = any(s.get("status") == "running" for s in results.values())
    return jsonify({"running": running, "results": results})


@app.route("/api/trades")
def api_trades():
    if os.path.exists(TRADE_LOG):
        with open(TRADE_LOG) as f:
            trades = json.load(f)
        return jsonify(trades)
    return jsonify([])


@app.route("/api/pnl")
def api_pnl():
    if not os.path.exists(TRADE_LOG):
        return jsonify({"trades": [], "total_pnl_pct": 0})
    with open(TRADE_LOG) as f:
        trades = json.load(f)
    pnl_trades = []
    for trade in trades:
        pnl_trades.append({
            "timestamp": trade.get("timestamp", ""),
            "ticker": trade.get("ticker", ""),
            "signal": trade.get("trading_agents", {}).get("signal", "Unknown"),
            "kronos_direction": trade.get("kronos", {}).get("direction", "Unknown"),
            "predicted_change": trade.get("kronos", {}).get("change_pct", 0),
            "entry_price": trade.get("kronos", {}).get("last_close", 0),
        })
    return jsonify({"trades": pnl_trades})


if __name__ == "__main__":
    # Auto-load Xiaomi API key
    auth_path = os.path.expanduser("~/.hermes/auth.json")
    if os.path.exists(auth_path):
        with open(auth_path) as f:
            data = json.load(f)
        creds = data.get("credential_pool", {}).get("xiaomi", [])
        if creds:
            key = creds[0].get("access_token")
            if key:
                os.environ["XIAOMI_API_KEY"] = key
                print(f"✅ Xiaomi API key loaded: {key[:10]}...")

    print("=" * 50)
    print("🚀 Trading Bot Dashboard")
    print(f"   Open: http://localhost:5555")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5555, debug=False)
