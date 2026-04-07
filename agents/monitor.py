"""
agents/monitor.py — The Improver.

Reads trade history from the database and:
  1. Produces a human-readable performance report
  2. Detects performance problems
  3. Generates a Claude prompt asking for exact system-prompt improvements
  4. Returns the improvement suggestion as structured text you can act on

The "self-improving" loop: run this weekly, paste the output into Cursor
with Cmd+L, apply the suggestions, bump the prompt version.
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import database as db

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT_PATH = Path("config/prompts/analyst_system.txt")

# Thresholds that trigger an improvement suggestion
_TARGET_WIN_RATE    = 0.55
_TARGET_CAL_ERROR   = 0.15   # below = well-calibrated


class PerformanceMonitor:

    def get_report(self, days: int = 7) -> str:
        """Human-readable markdown performance report."""
        stats = db.get_stats(days)
        lines = [
            f"## Performance Report — last {days} days",
            f"  Decisions analysed : {stats['total_decisions']}",
            f"  Trades executed    : {stats['total_trades']}",
        ]

        if stats["total_trades"] == 0:
            lines.append("  No resolved trades yet — keep running!")
            return "\n".join(lines)

        wr = stats["win_rate"]
        lines += [
            f"  Win rate           : {wr:.1%}  (target ≥ {_TARGET_WIN_RATE:.0%})",
            f"  Total PnL          : ${stats['total_pnl']:.2f}",
            f"  Avg edge taken     : {stats['avg_edge']:.1%}",
            f"  Avg confidence     : {stats['avg_confidence']:.1%}",
            f"  Calibration error  : {stats['calibration_error']:.3f}  (lower = better)",
        ]

        # Diagnosis
        problems = self._diagnose(stats)
        if problems:
            lines.append("\n### Issues detected:")
            for p in problems:
                lines.append(f"  ⚠  {p}")
        else:
            lines.append("\n✅ Performance within targets.")

        return "\n".join(lines)

    def _diagnose(self, stats: dict) -> list[str]:
        problems = []
        if stats["win_rate"] is not None and stats["win_rate"] < _TARGET_WIN_RATE:
            problems.append(
                f"Win rate {stats['win_rate']:.1%} is below target {_TARGET_WIN_RATE:.0%}. "
                "Claude may be overconfident or edge thresholds too loose."
            )
        if stats["calibration_error"] is not None and stats["calibration_error"] > _TARGET_CAL_ERROR:
            problems.append(
                f"High calibration error ({stats['calibration_error']:.3f}). "
                "Confidence scores don't match actual accuracy — raise the confidence threshold."
            )
        return problems

    # ─── Self-Improvement Prompt ─────────────────────────────────────────────

    def generate_improvement_prompt(self, days: int = 7) -> Optional[str]:
        """
        Returns a ready-to-paste Claude prompt that asks for specific
        system-prompt improvements.  Returns None if performance is fine.
        """
        stats  = db.get_stats(days)
        trades = db.get_trade_outcomes(days)

        if stats["total_trades"] < 5:
            logger.info("Not enough trades (%d) for meaningful improvement analysis.", stats["total_trades"])
            return None

        problems = self._diagnose(stats)
        if not problems:
            return None

        # Summarise losing trades for context
        losing = [t for t in trades if t.get("correct") == 0]
        losing_summary = []
        for t in losing[:5]:
            losing_summary.append(
                f"  - Q: {t['market_question'][:80]}  |  "
                f"rec={t['recommendation']}  confidence={t.get('confidence', 0):.2f}  "
                f"edge={t.get('edge', 0):.2f}  pnl=${t.get('pnl_usdc', 0):.2f}"
            )

        current_prompt = _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8") if _SYSTEM_PROMPT_PATH.exists() else "(not found)"

        return f"""
You are a prediction market meta-analyst reviewing a trading bot's system prompt.

=== PERFORMANCE DATA (last {days} days) ===
Win rate          : {stats['win_rate']:.1%}  (target ≥ {_TARGET_WIN_RATE:.0%})
Calibration error : {stats['calibration_error']:.3f}
Avg confidence    : {stats['avg_confidence']:.1%}
Avg edge taken    : {stats['avg_edge']:.1%}
Total PnL         : ${stats['total_pnl']:.2f}

=== LOSING TRADES (sample) ===
{chr(10).join(losing_summary) or "  (none available)"}

=== CURRENT SYSTEM PROMPT ===
{current_prompt}

=== YOUR TASK ===
Identify the root cause of the underperformance and suggest EXACTLY 3 targeted
changes to the system prompt above. For each change:

1. Quote the exact line(s) to replace
2. Provide the replacement text
3. Explain in one sentence why this should improve edge detection

Output as valid JSON:
{{
  "root_cause": "...",
  "changes": [
    {{"old": "...", "new": "...", "reason": "..."}},
    ...
  ]
}}
""".strip()

    # ─── Streak Tracking (for circuit breaker) ───────────────────────────────

    def current_losing_streak(self) -> int:
        """Count consecutive losses from the most recent trades."""
        trades = db.get_trade_outcomes(days=30)
        trades.sort(key=lambda t: t.get("timestamp", ""), reverse=True)
        streak = 0
        for t in trades:
            if t.get("correct") == 0:
                streak += 1
            else:
                break
        return streak
