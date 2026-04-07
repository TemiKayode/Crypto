"""
integrations/openclaw_bridge.py — Tool-using meta-analyst.

Runs a multi-turn Anthropic agent with file-read and database-query tools
so it can deeply analyse performance and suggest exact prompt edits.

No OpenClaw gateway required.  Uses the same ANTHROPIC_API_KEY as the bot.

If a gateway IS running (set OPENCLAW_GATEWAY_WS_URL), it tries that first
and falls back to the direct path automatically.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT_PATH = Path("config/prompts/analyst_system.txt")
_LOG_PATH           = Path("logs/bot.log")
_MODEL              = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

# ─── Tool definitions ────────────────────────────────────────────────────────

_TOOLS = [
    {
        "name": "read_file",
        "description": (
            "Read a text file from the project directory. "
            "Use this to inspect the system prompt, recent logs, or any config file."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path from project root, e.g. 'config/prompts/analyst_system.txt'",
                }
            },
            "required": ["path"],
        },
    },
    {
        "name": "query_stats",
        "description": (
            "Query aggregated trade statistics from the SQLite database. "
            "Returns win rate, PnL, calibration error, and sample losing trades."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "description": "Look-back window in days (default 7)",
                    "default": 7,
                }
            },
            "required": [],
        },
    },
    {
        "name": "list_files",
        "description": "List files in a project directory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Relative path of directory to list",
                    "default": ".",
                }
            },
            "required": [],
        },
    },
]


# ─── Tool executor ────────────────────────────────────────────────────────────

def _execute_tool(name: str, inputs: dict) -> str:
    try:
        if name == "read_file":
            p = Path(inputs["path"])
            if not p.exists():
                return f"File not found: {p}"
            content = p.read_text(encoding="utf-8", errors="replace")
            # Limit output to last 300 lines so it fits in context
            lines = content.splitlines()
            if len(lines) > 300:
                content = "\n".join(lines[-300:])
                content = f"[... truncated to last 300 lines ...]\n{content}"
            return content

        elif name == "query_stats":
            import database as db
            days = int(inputs.get("days", 7))
            stats  = db.get_stats(days)
            trades = db.get_trade_outcomes(days)
            losing = [t for t in trades if t.get("correct") == 0]

            result = {"stats": stats, "sample_losing_trades": []}
            for t in losing[:8]:
                result["sample_losing_trades"].append({
                    "question":       t.get("market_question", "")[:100],
                    "recommendation": t.get("recommendation"),
                    "confidence":     t.get("confidence"),
                    "edge":           t.get("edge"),
                    "pnl_usdc":       t.get("pnl_usdc"),
                    "reasoning":      t.get("reasoning", "")[:150],
                })
            return json.dumps(result, indent=2)

        elif name == "list_files":
            d = Path(inputs.get("directory", "."))
            if not d.exists():
                return f"Directory not found: {d}"
            entries = sorted(str(p) for p in d.iterdir() if not p.name.startswith("."))
            return "\n".join(entries)

        else:
            return f"Unknown tool: {name}"

    except Exception as exc:
        return f"Tool error ({name}): {exc}"


# ─── Agentic loop ─────────────────────────────────────────────────────────────

async def run_openclaw_improve(
    days: int = 7,
    agent_id: Optional[str] = None,    # kept for CLI compat, unused in direct mode
) -> str:
    """
    Run a tool-using meta-analyst and return its final text response.

    Tries the OpenClaw gateway first (if OPENCLAW_GATEWAY_WS_URL is set),
    then falls back to the direct Anthropic path.
    """
    gateway_url = os.getenv("OPENCLAW_GATEWAY_WS_URL", "")
    if gateway_url:
        result = await _try_openclaw_gateway(days, agent_id, gateway_url)
        if result is not None:
            return result
        logger.warning("OpenClaw gateway failed — falling back to direct Anthropic agent.")

    return await _run_direct_agent(days)


async def _try_openclaw_gateway(
    days: int,
    agent_id: Optional[str],
    gateway_url: str,
) -> Optional[str]:
    """Attempt to use the OpenClaw gateway; return None on any error."""
    try:
        from openclaw_sdk import OpenClawClient
        aid  = agent_id or os.getenv("OPENCLAW_AGENT_ID", "market-meta")
        task = _build_task_message(days)
        logger.info("Trying OpenClaw gateway %s agent=%s", gateway_url, aid)
        async with await OpenClawClient.connect(gateway_ws_url=gateway_url) as client:
            agent  = client.get_agent(aid)
            result = await agent.execute(task)
        if not result.success:
            logger.warning("OpenClaw agent returned failure: %s", result.error_message)
            return None
        return result.content
    except Exception as exc:
        logger.warning("OpenClaw gateway error: %s", exc)
        return None


async def _run_direct_agent(days: int) -> str:
    """
    Multi-turn Anthropic agent with read_file / query_stats tools.
    Reads the current system prompt, recent logs, and trade stats,
    then proposes specific edits.
    """
    import anthropic

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set.")

    client = anthropic.Anthropic(api_key=api_key)

    system = """You are a prediction-market trading-bot meta-analyst.
Your job: analyse the bot's recent performance and suggest SPECIFIC, actionable
improvements to config/prompts/analyst_system.txt.

Process:
1. Call query_stats to get performance numbers and sample losing trades.
2. Call read_file("config/prompts/analyst_system.txt") to read the current strategy.
3. Call read_file("logs/bot.log") to check for recurring errors or patterns.
4. Synthesise: identify the root cause of underperformance.
5. Output your final answer as:
   a) A 2-sentence root-cause diagnosis.
   b) Up to 5 exact prompt edits (quote old text → new text + 1-sentence reason).
   c) One config change (e.g. raise MIN_CONFIDENCE) if warranted.

Be concrete. Quote exact lines. Do not suggest vague improvements."""

    user_message = (
        f"Please analyse bot performance for the last {days} days and "
        "suggest specific improvements. Use your tools to gather the data."
    )

    messages: list[dict] = [{"role": "user", "content": user_message}]
    max_turns = 8

    for turn in range(max_turns):
        response = client.messages.create(
            model=_MODEL,
            max_tokens=2000,
            system=system,
            tools=_TOOLS,
            messages=messages,
        )

        # Append assistant response to history
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            # Extract text from the final response
            texts = [b.text for b in response.content if hasattr(b, "text")]
            return "\n".join(texts).strip()

        if response.stop_reason != "tool_use":
            break

        # Execute tool calls and build tool_result blocks
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            logger.info("Meta-agent calling tool: %s(%s)", block.name, list(block.input.keys()))
            output = _execute_tool(block.name, block.input)
            tool_results.append({
                "type":        "tool_result",
                "tool_use_id": block.id,
                "content":     output,
            })

        messages.append({"role": "user", "content": tool_results})

    return "Meta-analyst did not produce a final answer within the turn limit."


# ─── Task message builder (kept for OpenClaw gateway path) ───────────────────

def _build_task_message(days: int) -> str:
    from agents.monitor import PerformanceMonitor
    monitor = PerformanceMonitor()
    report  = monitor.get_report(days)
    prompt  = monitor.generate_improvement_prompt(days)

    if prompt:
        return (
            f"{prompt}\n\n"
            f"=== FULL PERFORMANCE REPORT ({days}d) ===\n{report}\n"
        )
    return (
        "You are helping tune a prediction-market trading bot.\n\n"
        f"=== PERFORMANCE REPORT (last {days} days) ===\n{report}\n\n"
        "No automatic improvement brief was generated (not enough resolved trades "
        "or metrics within targets). Summarise risks, what to monitor next, and "
        "any optional prompt tweaks for config/prompts/analyst_system.txt."
    )
