"""
agents/claude_analyst.py — The Thinker.

Wraps Claude API with:
  - System prompt loaded from disk (hot-reloadable — change the file, restart the bot)
  - Exponential back-off retry on transient API errors
  - JSON output validation and graceful fallback
  - Token usage tracking for cost awareness
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

import anthropic

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT_PATH = Path("config/prompts/analyst_system.txt")
_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
_MAX_TOKENS = 400
_TEMPERATURE = 0.2          # Low = consistent, deterministic analysis
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 2.0     # seconds


class ClaudeAnalyst:
    """Sends market data to Claude and parses a structured trading decision."""

    def __init__(self) -> None:
        self.client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self._system_prompt: Optional[str] = None
        self._prompt_mtime: float = 0.0
        self.tokens_used_total: int = 0

    # ─── System Prompt (hot-reloadable) ─────────────────────────────────────

    @property
    def system_prompt(self) -> str:
        """Read system prompt from disk; reload if the file has changed."""
        try:
            mtime = _SYSTEM_PROMPT_PATH.stat().st_mtime
        except FileNotFoundError:
            logger.warning("System prompt file not found, using built-in fallback.")
            return self._fallback_prompt()

        if self._system_prompt is None or mtime != self._prompt_mtime:
            self._system_prompt = _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
            self._prompt_mtime = mtime
            logger.info("System prompt loaded from %s", _SYSTEM_PROMPT_PATH)

        return self._system_prompt

    def _fallback_prompt(self) -> str:
        return (
            "You are a prediction market analyst. "
            "Analyse the market data and output ONLY valid JSON with keys: "
            "probability (float), edge (float), recommendation (BUY_YES|BUY_NO|HOLD), "
            "confidence (float), reasoning (string). "
            "Trade only if edge>0.10 and confidence>0.70, otherwise HOLD."
        )

    # ─── Analysis ───────────────────────────────────────────────────────────

    def analyze(self, market_payload: dict) -> dict:
        """
        Send market_payload to Claude and return a parsed decision dict.

        Returns a HOLD decision on any unrecoverable error so the bot
        never crashes due to API issues.
        """
        user_message = json.dumps(market_payload, indent=2)

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = self.client.messages.create(
                    model=_MODEL,
                    max_tokens=_MAX_TOKENS,
                    temperature=_TEMPERATURE,
                    system=self.system_prompt,
                    messages=[{"role": "user", "content": user_message}],
                )

                # Track usage
                usage = response.usage
                tokens = (usage.input_tokens or 0) + (usage.output_tokens or 0)
                self.tokens_used_total += tokens
                logger.debug("Tokens this call: %d  |  total: %d", tokens, self.tokens_used_total)

                raw = response.content[0].text.strip()
                return self._parse(raw, market_payload)

            except anthropic.RateLimitError as exc:
                wait = _RETRY_BASE_DELAY * (2 ** attempt)
                logger.warning("Rate limit hit (attempt %d/%d). Retrying in %.1fs…", attempt, _MAX_RETRIES, wait)
                time.sleep(wait)

            except anthropic.APIStatusError as exc:
                if exc.status_code >= 500:
                    wait = _RETRY_BASE_DELAY * (2 ** attempt)
                    logger.warning("Server error %d (attempt %d/%d). Retrying in %.1fs…",
                                   exc.status_code, attempt, _MAX_RETRIES, wait)
                    time.sleep(wait)
                else:
                    body = str(exc).lower()
                    fatal = exc.status_code in (401, 403) or any(
                        w in body for w in ("balance", "credit", "billing", "quota", "payment")
                    )
                    logger.error("Non-retryable API error %d: %s", exc.status_code, exc)
                    if fatal:
                        return self._safe_hold(
                            f"Claude API blocked ({exc.status_code}): add billing or wait for quota reset.",
                            api_fatal=True,
                        )
                    break

            except Exception as exc:
                logger.error("Unexpected error calling Claude (attempt %d/%d): %s", attempt, _MAX_RETRIES, exc)
                if attempt < _MAX_RETRIES:
                    time.sleep(_RETRY_BASE_DELAY)
                else:
                    break

        return self._safe_hold("Claude API unavailable after retries")

    # ─── Parsing + Validation ────────────────────────────────────────────────

    def _parse(self, raw: str, market_payload: dict) -> dict:
        """Parse Claude's JSON output and validate required fields."""
        # Claude sometimes wraps in a code fence despite instructions
        if "```" in raw:
            raw = raw.split("```")[1].strip().lstrip("json").strip()

        # Extract first {...} block if there's surrounding text
        start = raw.find("{")
        end   = raw.rfind("}") + 1
        if start == -1 or end == 0:
            logger.error("No JSON object found in Claude response: %r", raw)
            return self._safe_hold("Malformed response")

        try:
            parsed = json.loads(raw[start:end])
        except json.JSONDecodeError as exc:
            logger.error("JSON parse error: %s | raw: %r", exc, raw)
            return self._safe_hold("JSON parse error")

        # Coerce and validate
        probability  = float(parsed.get("probability", 0.5))
        edge         = float(parsed.get("edge", 0.0))
        confidence   = float(parsed.get("confidence", 0.0))
        recommendation = str(parsed.get("recommendation", "HOLD")).upper()
        reasoning    = str(parsed.get("reasoning", ""))

        if recommendation not in ("BUY_YES", "BUY_NO", "HOLD"):
            logger.warning("Unknown recommendation %r — defaulting to HOLD", recommendation)
            recommendation = "HOLD"

        # Safety: enforce thresholds even if Claude ignores the rules
        min_edge = float(os.getenv("MIN_EDGE", "0.10"))
        min_conf = float(os.getenv("MIN_CONFIDENCE", "0.70"))

        if recommendation != "HOLD":
            if abs(edge) < min_edge or confidence < min_conf:
                logger.info(
                    "Claude recommended %s but thresholds not met "
                    "(edge=%.3f, confidence=%.3f) — forcing HOLD",
                    recommendation, edge, confidence,
                )
                recommendation = "HOLD"

        return {
            "probability":    round(probability, 4),
            "edge":           round(edge, 4),
            "recommendation": recommendation,
            "confidence":     round(confidence, 4),
            "reasoning":      reasoning[:500],   # cap length
        }

    @staticmethod
    def _safe_hold(reason: str, *, api_fatal: bool = False) -> dict:
        out = {
            "probability":    0.5,
            "edge":           0.0,
            "recommendation": "HOLD",
            "confidence":     0.0,
            "reasoning":      reason,
        }
        if api_fatal:
            out["_api_fatal"] = True
        return out
