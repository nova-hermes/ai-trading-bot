# 🤖 AI Trading Bot

A multi-agent AI trading system that combines chart pattern recognition (Kronos) with LLM-based multi-agent debate (TradingAgents) to generate trading signals.

## ⚠️ Disclaimer

**This is a research project, not a financial advisor.** Backtesting shows the current strategy does NOT beat buy-and-hold. Do not use with real money.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR                          │
│                                                         │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │  Kronos   │───▶│ TradingAgents│───▶│ Paper Trade  │  │
│  │ (Chart AI)│    │ (Multi-Agent │    │   Logger     │  │
│  │          │    │    Debate)    │    │              │  │
│  └──────────┘    └──────────────┘    └──────────────┘  │
│       │                │                    │           │
│       ▼                ▼                    ▼           │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │ Prediction│    │ • Market     │    │ JSON Log     │  │
│  │ • 7-day   │    │ • News       │    │ • Timestamp  │  │
│  │ • OHLCV   │    │ • Bull/Bear  │    │ • Signal     │  │
│  │ • Direction│    │ • Risk Mgmt  │    │ • P&L        │  │
│  └──────────┘    │ • Trader     │    └──────────────┘  │
│                  └──────────────┘                       │
└─────────────────────────────────────────────────────────┘
```

## Components

### 1. Kronos — Chart Pattern Recognition
- Foundation model trained on 12 billion candlestick records from 45 exchanges
- Predicts future price movement from historical OHLCV data
- Models: 4M to 500M parameters (we use the 25M "small" variant)
- Runs on CPU, no GPU needed

### 2. TradingAgents — Multi-Agent Debate
- 56K+ stars on GitHub, Apache 2.0 license
- Simulates a trading floor with multiple AI agents:
  - **Market Analyst** — technical indicators (RSI, MACD, Bollinger)
  - **News Analyst** — recent news analysis
  - **Bull Researcher** — argues to buy
  - **Bear Researcher** — argues to sell
  - **Risk Managers** — aggressive, conservative, neutral debate
  - **Trader** — final execution decision
- Uses LLM API (Xiaomi mimo-v2.5-pro) for all agents

### 3. Dashboard — Visualization
- Web-based UI with interactive charts
- Real-time analysis progress tracking
- Expandable debate sections showing full agent reasoning
- Trade history with signal logging

### 4. Backtester — Performance Analysis
- Runs predictions on historical data
- Compares against technical indicators
- Calculates: win rate, profit factor, max drawdown, Sharpe ratio
- Simulates trading strategy with $10K starting capital

## Quick Start

### Prerequisites
- Python 3.10+
- LLM API key (Xiaomi, OpenRouter, or OpenAI)

### Installation

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/ai-trading-bot.git
cd ai-trading-bot

# Install dependencies
pip install -r requirements.txt

# Clone Kronos and TradingAgents
git clone https://github.com/shiyu-coder/Kronos.git
git clone https://github.com/TauricResearch/TradingAgents.git

# Install TradingAgents
cd TradingAgents && pip install . && cd ..

# Set up API key
export XIAOMI_API_KEY="your-key-here"
# or
export OPENROUTER_API_KEY="your-key-here"
```

### Run Dashboard

```bash
cd dashboard
python3 app.py
# Open http://localhost:5555
```

### Run Backtest

```bash
python3 backtest.py --days 90 --ticker BTC-USD
```

### Run Analysis (CLI)

```bash
python3 orchestrator.py
```

## Supported Coins

Any coin available on Yahoo Finance: BTC, ETH, SOL, XRP, DOGE, ADA, AVAX, LINK, and more.

## Project Structure

```
ai-trading-bot/
├── orchestrator.py          # Main pipeline script
├── backtest.py              # Backtesting framework
├── dashboard/
│   ├── app.py               # Flask web server
│   ├── worker.py            # Analysis worker process
│   └── templates/
│       └── index.html       # Dashboard UI
├── results/
│   ├── paper_trades.json    # Trade log
│   └── backtest_results.json # Backtest results
└── README.md
```

## Backtest Results (90 days, BTC-USD)

| Metric | Value |
|--------|-------|
| Kronos Direction Accuracy | 34.4% |
| Combined Win Rate | 12.5% |
| Strategy Return | -21.62% |
| Buy & Hold Return | +6.70% |
| Alpha | -28.32% |

**Verdict:** ❌ Does not beat random. Research project only.

## What Would Make This Profitable

1. Better data sources (on-chain metrics, social sentiment, order book data)
2. Ensemble of multiple models (not just Kronos)
3. Rigorous backtesting across multiple assets and timeframes
4. Risk management (stop-losses, position sizing, portfolio theory)
5. Real-time data feeds (not delayed Yahoo Finance)

## Tech Stack

- **AI Models:** Kronos (PyTorch), TradingAgents (LangChain/LangGraph)
- **LLM:** Xiaomi mimo-v2.5-pro (or OpenRouter/OpenAI)
- **Data:** yfinance (Yahoo Finance API)
- **Backend:** Flask (Python)
- **Frontend:** Vanilla JS + Chart.js
- **No external databases** — JSON file logging

## License

MIT License — see [LICENSE](LICENSE) for details.

## Acknowledgments

- [Kronos](https://github.com/shiyu-coder/Kronos) — Foundation model for financial markets (AAAI 2026)
- [TradingAgents](https://github.com/TauricResearch/TradingAgents) — Multi-agent LLM trading framework
- [@WEB3_furture](https://x.com/WEB3_furture) — Original concept inspiration
