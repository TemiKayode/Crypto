# Crypto

Streamlit dashboard + (WIP) prediction-market trading bot scaffolding.

## What’s in this repo

- **Dashboard**: `dashboard.py` — a simple Streamlit app that plots sample “price” and “PnL” using Plotly.
- **Bot (runner)**: `agents/orchestrator.py` — orchestrates fetching markets, calling an LLM analyst, and (paper/live) execution.
- **Bot (analyst)**: `agents/claude_analyst.py` — wraps the Anthropic API and expects JSON-only trading decisions.
- **Bot (monitor)**: `agents/monitor.py` — generates a performance report + improvement prompt for the system prompt.
- **System prompt**: `config/prompts/analyst_system.txt`
- **Meta-analyst tooling**: `integrations/openclaw_bridge.py`

## Quickstart (Windows / PowerShell)

Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### Run the dashboard

Install dependencies:

```powershell
pip install streamlit pandas plotly
```

Run:

```powershell
streamlit run .\dashboard.py
```

## Trading bot (notes)

`agents/orchestrator.py` references modules that are **not present in this folder**:

- `database`
- `market_data`

If you add those modules (or if they exist in another folder you intended to include), the orchestrator is designed to:

- fetch market data (Polymarket, headlines, BTC price)
- send a market payload to the LLM analyst
- enforce thresholds (`MIN_EDGE`, `MIN_CONFIDENCE`)
- optionally paper trade vs submit live orders
- log decisions/trades to a database
- apply circuit breaker logic after losing streaks

### Environment variables

At minimum (for analysis calls):

- **`ANTHROPIC_API_KEY`**: required for `agents/claude_analyst.py`
- **`ANTHROPIC_MODEL`** (optional): defaults to `claude-sonnet-4-6`

Risk/execution controls (optional):

- **`PAPER_TRADING`**: `true` (default) or `false`
- **`MAX_TRADE_SIZE_USDC`**: defaults to `10`
- **`TRADES_PER_SCAN_LIMIT`**: defaults to `1`
- **`MAX_LOSING_STREAK`**: defaults to `5`
- **`MIN_EDGE`**: defaults to `0.10`
- **`MIN_CONFIDENCE`**: defaults to `0.70`

Live trading only (Polymarket CLOB via `py_clob_client`):

- **`POLYMARKET_PRIVATE_KEY`**
- **`POLYMARKET_CHAIN_ID`** (optional): defaults to `137`

OpenClaw gateway integration (optional):

- **`OPENCLAW_GATEWAY_WS_URL`**
- **`OPENCLAW_AGENT_ID`**

### Logs

- Bot logs are expected at `logs/bot.log` (and `logs/` is ignored by `.gitignore`).

## Next steps (if you want this runnable end-to-end)

1. Add `requirements.txt` (or `pyproject.toml`) so installs are reproducible.
2. Add the missing `database.py` and `market_data.py` (or point imports to the correct modules).
3. Add a small CLI entrypoint (e.g. `python -m crypto_bot`) to run `scan_and_trade()` on a schedule.

