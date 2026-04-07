"""
agents/orchestrator.py — The Runner.

Ties together market data, Claude analysis, execution (paper or live),
and logging.  Includes:

  • Circuit breaker  — pauses trading after MAX_LOSING_STREAK losses
  • Position sizing  — trade size scales with confidence (Kelly-lite)
  • Deduplication    — won't re-analyse the same market within DEDUP_MINUTES
  • Rate limiting    — stays within API limits
  • Telegram alerts  — optional, sent when a trade fires
"""

import asyncio
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import database as db
from agents.claude_analyst import ClaudeAnalyst
from agents.monitor import PerformanceMonitor
from market_data import MarketDataFetcher

logger = logging.getLogger(__name__)

# ─── Config ──────────────────────────────────────────────────────────────────
_PAPER_TRADING      = os.getenv("PAPER_TRADING", "true").lower() == "true"
_MAX_TRADE_SIZE     = float(os.getenv("MAX_TRADE_SIZE_USDC", "10"))
_MAX_LOSING_STREAK  = int(os.getenv("MAX_LOSING_STREAK", "5"))
_MAX_MARKETS        = int(os.getenv("MAX_MARKETS_PER_SCAN", "5"))
_DELAY_BETWEEN_CALLS = 1.5   # seconds between Claude calls to avoid rate limits
_DEDUP_MINUTES      = 60     # don't re-analyse same market within this window
_MIN_HOURS_TO_EXPIRY = 1.0   # skip markets resolving in < 1 hour
# After each scan, execute at most this many non-HOLD signals, ranked by ROI score (edge×conf).
# Set to 0 for no limit (legacy: trade every signal in the scan).
_TRADES_PER_SCAN_LIMIT = int(os.getenv("TRADES_PER_SCAN_LIMIT", "1"))


def _roi_score(decision: dict, info: dict) -> float:
    """Higher = better expected risk-adjusted opportunity (proxy, not literal ROI)."""
    edge = abs(float(decision.get("edge", 0.0)))
    conf = max(0.0, min(1.0, float(decision.get("confidence", 0.0))))
    vol = float(info.get("volume_24h") or 0.0)
    # Tiny tie-break toward liquid books
    liq = min(0.05, vol / 10_000_000.0 * 0.05)
    return edge * conf + liq


class TradingOrchestrator:

    def __init__(self, telegram_notify=None) -> None:
        """
        Args:
            telegram_notify: optional async callable(message: str) for alerts
        """
        self.analyst  = ClaudeAnalyst()
        self.fetcher  = MarketDataFetcher()
        self.monitor  = PerformanceMonitor()
        self._notify  = telegram_notify
        self._paused  = False
        self._analysed_this_session: dict[str, datetime] = {}

    # ─── Public API ──────────────────────────────────────────────────────────

    def pause(self)  -> None: self._paused = True
    def resume(self) -> None: self._paused = False

    async def scan_and_trade(self, keyword: Optional[str] = None) -> dict:
        """
        Single scan iteration.  Fetches markets, analyses each with Claude,
        executes trades that pass thresholds.

        Returns a summary dict for Telegram / logging.
        """
        if self._paused:
            return {"status": "paused", "trades": 0, "decisions": 0}

        # ── Circuit breaker ─────────────────────────────────────────────────
        streak = self.monitor.current_losing_streak()
        if streak >= _MAX_LOSING_STREAK:
            msg = (
                f"🛑 Circuit breaker: {streak} consecutive losses. "
                "Trading paused. Fix the system prompt then /resume."
            )
            logger.warning(msg)
            self._paused = True
            await self._send(msg)
            return {"status": "circuit_breaker", "streak": streak, "trades": 0}

        # ── Fetch data ───────────────────────────────────────────────────────
        btc = self.fetcher.get_btc_price()
        headlines = self.fetcher.get_crypto_headlines()

        markets = self.fetcher.get_markets(keyword=keyword, limit=50)
        if not markets:
            logger.warning("No markets returned from Polymarket (volume filter may be too strict or API down).")
            return {"status": "no_markets", "trades": 0, "decisions": 0}

        # Take top N by volume
        markets = markets[:_MAX_MARKETS]

        results: list[dict] = []
        trade_count = 0
        collected: list[dict] = []

        for market in markets:
            info = self.fetcher.extract_prices(market)

            # Skip if resolving too soon
            hours = self.fetcher.hours_until_expiry(info["end_date"])
            if hours is not None and hours < _MIN_HOURS_TO_EXPIRY:
                logger.debug("Skipping market expiring in %.1fh: %s", hours, info["question"][:60])
                continue

            # Deduplication check
            mid = info["market_id"]
            if self._recently_analysed(mid):
                logger.debug("Skipping recently analysed market: %s", mid)
                continue
            self._analysed_this_session[mid] = datetime.now(timezone.utc)

            # Build payload for Claude — richer context = better decisions
            hours_left = self.fetcher.hours_until_expiry(info["end_date"])
            payload = {
                "market_question":   info["question"],
                "event_title":       info.get("event_title", ""),
                "description":       info.get("description", "")[:300],
                "yes_price":         info["yes_price"],
                "no_price":          info["no_price"],
                "volume_24h":        info["volume_24h"],
                "liquidity":         info.get("liquidity", 0),
                "spread":            info.get("spread", 0),
                "price_change_24h":  info.get("price_change_24h", 0),
                "price_change_1h":   info.get("price_change_1h", 0),
                "hours_until_expiry": round(hours_left, 1) if hours_left else None,
                "btc_price":         btc["price"],
                "btc_delta_5m":      btc["delta_5m"],
                "btc_change_24h":    btc["change_24h"],
                "end_date":          info["end_date"],
                "headlines":         headlines,
            }

            decision = self.analyst.analyze(payload)
            logger.info(
                "Market: %s…  →  %s  (edge=%.3f conf=%.2f)",
                info["question"][:60],
                decision["recommendation"],
                decision["edge"],
                decision["confidence"],
            )

            collected.append({"info": info, "payload": payload, "decision": decision, "mid": mid})

            if decision.get("_api_fatal"):
                logger.error("Stopping scan early: %s", decision.get("reasoning", ""))
                break

            await asyncio.sleep(_DELAY_BETWEEN_CALLS)

        # Rank actionable signals; execute only the best (limit) per scan
        actionable_idx: list[tuple[int, float]] = []
        for i, row in enumerate(collected):
            d = row["decision"]
            if d.get("_api_fatal"):
                continue
            if d["recommendation"] == "HOLD":
                continue
            actionable_idx.append((i, _roi_score(d, row["info"])))

        actionable_idx.sort(key=lambda t: t[1], reverse=True)
        if _TRADES_PER_SCAN_LIMIT > 0:
            chosen: set[int] = {i for i, _ in actionable_idx[:_TRADES_PER_SCAN_LIMIT]}
        else:
            chosen = {i for i, _ in actionable_idx}

        for rank, (idx, score) in enumerate(actionable_idx, start=1):
            if idx in chosen:
                q = collected[idx]["info"]["question"][:55]
                logger.info("Selected for execution (signal rank %d, score=%.4f): %s…", rank, score, q)

        for idx, row in enumerate(collected):
            info     = row["info"]
            payload  = row["payload"]
            decision = row["decision"]
            mid      = row["mid"]

            analysis_db = {k: v for k, v in decision.items() if not str(k).startswith("_")}
            raw_action = decision["recommendation"]
            execute = idx in chosen and raw_action != "HOLD" and not decision.get("_api_fatal")

            action   = raw_action if execute else "HOLD"
            trade_sz = 0.0
            if execute:
                trade_sz = self._position_size(decision)
                await self._execute(info, decision, trade_sz)
                trade_count += 1
            elif raw_action != "HOLD" and not decision.get("_api_fatal"):
                logger.info(
                    "Not trading this scan (lower ROI vs peers): %s…  score=%.4f",
                    info["question"][:55],
                    _roi_score(decision, info),
                )

            db.log_decision(
                market_id       = mid,
                market_question = info["question"],
                market_payload  = payload,
                analysis        = analysis_db,
                action_taken    = action,
                trade_size_usdc = trade_sz,
                paper_trade     = _PAPER_TRADING,
            )

            results.append({
                "question":       info["question"][:80],
                "recommendation": raw_action,
                "edge":           decision["edge"],
                "confidence":     decision["confidence"],
                "executed":       execute,
            })

        return {
            "status":    "ok",
            "btc_price": btc["price"],
            "decisions": len(results),
            "trades":    trade_count,
            "results":   results,
        }

    # ─── Position Sizing (Kelly-lite) ────────────────────────────────────────

    def _position_size(self, decision: dict) -> float:
        """
        Scale trade size between 25%–100% of MAX_TRADE_SIZE based on confidence.
        Never trade more than MAX_TRADE_SIZE regardless of confidence.
        """
        conf = max(0.0, min(1.0, decision.get("confidence", 0.7)))
        # Linear scale: 0.70 conf → 25% of max, 1.0 conf → 100%
        fraction = 0.25 + 0.75 * ((conf - 0.70) / 0.30)
        fraction = max(0.25, min(1.0, fraction))
        return round(_MAX_TRADE_SIZE * fraction, 2)

    # ─── Execution ───────────────────────────────────────────────────────────

    async def _execute(self, info: dict, decision: dict, size: float) -> None:
        mode = "📝 PAPER" if _PAPER_TRADING else "💰 LIVE"
        rec  = decision["recommendation"]
        msg  = (
            f"{mode} TRADE\n"
            f"  {rec} @ {info['yes_price'] if rec == 'BUY_YES' else info['no_price']:.3f}\n"
            f"  Market: {info['question'][:70]}\n"
            f"  Size: ${size:.2f}  Edge: {decision['edge']:.1%}  Conf: {decision['confidence']:.1%}\n"
            f"  Reasoning: {decision['reasoning'][:120]}"
        )
        logger.info(msg)
        await self._send(msg)

        if not _PAPER_TRADING:
            self._submit_live_order(info, decision, size)

    def _submit_live_order(self, info: dict, decision: dict, size: float) -> None:
        """
        Real order submission via py_clob_client.
        Only reached when PAPER_TRADING=false.

        token_ids from extract_prices is [yes_token_id, no_token_id] (index 0 = YES, 1 = NO).
        """
        try:
            from py_clob_client.client import ClobClient
            from py_clob_client.clob_types import MarketOrderArgs, OrderType

            pk = os.getenv("POLYMARKET_PRIVATE_KEY")
            chain_id = int(os.getenv("POLYMARKET_CHAIN_ID", "137"))
            if not pk:
                logger.error("POLYMARKET_PRIVATE_KEY not set — cannot submit live order.")
                return

            token_ids = info.get("token_ids", [])
            if len(token_ids) < 2:
                logger.error(
                    "Market %s has fewer than 2 token_ids (%s) — cannot submit order.",
                    info.get("market_id"), token_ids,
                )
                return

            # Gamma API returns [yes_token_id, no_token_id]
            side     = decision["recommendation"]
            token_id = token_ids[0] if side == "BUY_YES" else token_ids[1]

            client = ClobClient(
                host="https://clob.polymarket.com",
                chain_id=chain_id,
                key=pk,
            )
            order_args = MarketOrderArgs(token_id=token_id, amount=size)
            signed = client.create_market_order(order_args)
            resp   = client.post_order(signed, OrderType.FOK)
            logger.info("Live order submitted: %s", resp)
        except ImportError:
            logger.error("py_clob_client not installed — cannot submit live order.")
        except Exception as exc:
            logger.error("Live order submission failed: %s", exc)

    # ─── Helpers ─────────────────────────────────────────────────────────────

    def _recently_analysed(self, market_id: str) -> bool:
        last = self._analysed_this_session.get(market_id)
        if last is None:
            return False
        return (datetime.now(timezone.utc) - last) < timedelta(minutes=_DEDUP_MINUTES)

    async def _send(self, message: str) -> None:
        if self._notify:
            try:
                await self._notify(message)
            except Exception as exc:
                logger.warning("Telegram notify failed: %s", exc)
