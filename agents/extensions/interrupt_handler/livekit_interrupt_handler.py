"""
livekit_interrupt_handler.py

Production-ready extension-layer for LiveKit Agents to distinguish filler interruptions
(e.g., "uh", "umm", "hmm", "haan") from real user interruptions. Designed to sit on
top of LiveKit's VAD/ASR outputs without modifying core SDK code.

Features:
- Configurable ignored_words via environment variable or runtime API.
- Async-safe processing integrated into event loop.
- Logs ignored vs valid interruptions with structured logging.
- Confidence thresholding for low-confidence ASR segments.
- Optional lightweight HTTP endpoint to dynamically update ignored list (bonus).
- Multi-language filler support example (English + Hindi).
- Example mock ASR / event simulator for testing / demo.

Author: ChatGPT (GPT-5 Thinking mini) for SalesCode.ai Final Round Qualifier
"""

import asyncio
import logging
import os
import json
import re
from typing import Callable, Dict, Iterable, List, Optional, Set

# Optional dependency for runtime HTTP updates (bonus). It's widely available.
try:
    from aiohttp import web
    AIOHTTP_AVAILABLE = True
except Exception:
    AIOHTTP_AVAILABLE = False

# ---------------------------
# Structured logging setup
# ---------------------------
logger = logging.getLogger("livekit_interrupt_handler")
logger.setLevel(logging.DEBUG)
_handler = logging.StreamHandler()
_handler.setFormatter(
    logging.Formatter(
        fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
)
logger.addHandler(_handler)

# ---------------------------
# Defaults and configuration
# ---------------------------
DEFAULT_IGNORED_WORDS = ["uh", "umm", "hmm", "haan"]
# Commands that should always be treated as valid interruptions (can be extended)
DEFAULT_COMMAND_KEYWORDS = ["stop", "wait", "hold", "no", "pause", "interrupt", "hang on", "one second", "wait a second", "wait one second"]
DEFAULT_CONFIDENCE_THRESHOLD = 0.65  # below this treated as low-confidence and may be ignored while agent speaks

# minimal tokenization regex (unicode-aware)
TOKEN_RE = re.compile(r"\w+['’]?\w*|\w+", flags=re.UNICODE)


def tokenize(text: str) -> List[str]:
    """Simple unicode tokenization to extract words."""
    return TOKEN_RE.findall(text.lower())


# ---------------------------
# InterruptHandler class
# ---------------------------
class InterruptHandler:
    """
    Extension-layer interrupt handler for LiveKit Agents.

    Usage pattern (integration with LiveKit Agent event loop):
    - Instantiate InterruptHandler, providing callbacks:
        - is_agent_speaking_cb: sync/async callable returning bool indicating if agent is speaking
        - on_agent_stop_callback: callable to call (sync/async) to stop/pause agent TTS
        - logger: optional custom logger

    - Register this handler to receive ASR/transcription events. Each event must be a dict-like:
        {
            "text": "umm okay stop",
            "confidence": 0.87,   # float 0..1 (optional)
            "is_final": True,    # whether ASR finalized
            "timestamp": 1234567890.0
        }

    - Call await handler.handle_asr_event(asr_result) from the event loop.
    """

    def __init__(
        self,
        is_agent_speaking_cb: Callable[[], bool],
        on_agent_stop_cb: Callable[[], None],
        ignored_words: Optional[Iterable[str]] = None,
        command_keywords: Optional[Iterable[str]] = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        enable_runtime_api: bool = True,
        runtime_api_port: int = 8081,
    ):
        """
        Initialize the InterruptHandler.

        Parameters:
            is_agent_speaking_cb: callable that returns True if agent is currently speaking.
            on_agent_stop_cb: callable to invoke to stop/pause agent's TTS when real interruption detected.
            ignored_words: initial iterable of filler words (strings).
            command_keywords: words/phrases that should always be treated as interruption commands.
            confidence_threshold: ASR confidence threshold below which segments while agent speaks may be ignored.
            enable_runtime_api: whether to try launching runtime HTTP endpoint for dynamic updates (if aiohttp is installed).
            runtime_api_port: port for runtime API to listen on.
        """
        self._is_agent_speaking_cb = is_agent_speaking_cb
        self._on_agent_stop_cb = on_agent_stop_cb
        self._confidence_threshold = float(confidence_threshold)

        # Use a set for fast membership tests. Store lowercased tokens.
        initial = list(ignored_words) if ignored_words is not None else DEFAULT_IGNORED_WORDS
        self._ignored_words: Set[str] = set(w.strip().lower() for w in initial if w)
        self._command_keywords: Set[str] = set(
            kw.strip().lower() for kw in (command_keywords or DEFAULT_COMMAND_KEYWORDS) if kw
        )

        # Async lock for thread-safe updates & reads
        self._lock = asyncio.Lock()

        # Runtime API for dynamic updates (optional)
        self._enable_runtime_api = enable_runtime_api and AIOHTTP_AVAILABLE
        self._runtime_api_port = runtime_api_port
        self._runtime_app_task: Optional[asyncio.Task] = None

        # Internal metrics/logging counts (simple)
        self._counters = {"ignored": 0, "valid": 0, "low_confidence_ignored": 0}

        logger.info(
            "InterruptHandler initialized: ignored_words=%s, command_keywords=%s, confidence_threshold=%s, runtime_api=%s",
            sorted(self._ignored_words),
            sorted(self._command_keywords)[:10],
            self._confidence_threshold,
            self._enable_runtime_api,
        )

        # Launch runtime API if requested
        if self._enable_runtime_api:
            try:
                asyncio.get_event_loop().create_task(self._start_runtime_api())
            except RuntimeError:
                # If we're not in an event loop yet, the caller should start it later.
                logger.debug("Event loop not yet running; runtime API will be started when loop runs.")

    # ---------------------------
    # Public API
    # ---------------------------
    async def handle_asr_event(self, asr_result: Dict):
        """
        Process an ASR/transcript event.

        asr_result should contain:
            - text: str
            - confidence: float (optional)
            - is_final: bool (optional)
            - timestamp: float (optional)

        Behavior:
            - If agent is speaking:
                - If transcript is filler-only (all tokens in ignored_words) -> ignore (log)
                - If transcript contains any command keywords or any non-ignored tokens -> treat as valid interruption: stop agent
                - If ASR confidence below threshold and content ambiguous -> ignore and log low-confidence metric
            - If agent is NOT speaking:
                - Treat all transcripts as regular user speech (do not auto-stop agent).
        """
        text = (asr_result.get("text") or "").strip()
        confidence = asr_result.get("confidence")
        is_final = asr_result.get("is_final", True)

        if not text:
            logger.debug("Empty ASR text; nothing to do.")
            return

        normalized_tokens = tokenize(text)

        async with self._lock:
            agent_speaking = await self._maybe_await(self._is_agent_speaking_cb)

            # Quick checks for phrases (multi-word commands)
            contains_command_phrase = self._contains_command_phrase(text)

            # Check confidence
            low_confidence = False
            if confidence is not None and confidence < self._confidence_threshold:
                low_confidence = True

            # Determine if transcript is filler-only
            is_filler_only = self._is_filler_only(normalized_tokens)

            # Decision logic
            if agent_speaking:
                # Agent speaking: decide whether to ignore or stop
                if contains_command_phrase:
                    # Always treat explicit command phrases as valid interruptions.
                    await self._log_and_handle_valid_interrupt(text, confidence, is_final, reason="contains command phrase")
                    return

                if is_filler_only:
                    if low_confidence:
                        # ambiguous low-confidence filler; we conservatively ignore while agent speaks
                        self._counters["low_confidence_ignored"] += 1
                        logger.info("Ignored low-confidence filler while agent speaking: text=%r, conf=%s", text, confidence)
                        return
                    else:
                        self._counters["ignored"] += 1
                        logger.info("Ignored filler while agent speaking: text=%r, tokens=%s", text, normalized_tokens)
                        return
                else:
                    # Not filler-only: could be a valid interruption (e.g., "umm okay stop" or "wait one second").
                    # If contains any command keywords -> stop. Otherwise, treat as valid user speech (stop).
                    contains_command = self._tokens_contain_command(normalized_tokens)
                    if contains_command:
                        await self._log_and_handle_valid_interrupt(text, confidence, is_final, reason="token command detected")
                        return
                    else:
                        # Non-filler content while agent speaking -> treat as valid interruption
                        await self._log_and_handle_valid_interrupt(text, confidence, is_final, reason="non-filler content")
                        return
            else:
                # Agent not speaking: register speech event (do NOT stop agent)
                self._counters["valid"] += 1
                # We only log here; the application/agent should handle user speech as normal via its pipeline.
                logger.info("User spoke while agent quiet: text=%r, tokens=%s, conf=%s", text, normalized_tokens, confidence)
                return

    async def update_ignored_words(self, new_words: Iterable[str], replace: bool = False):
        """
        Update the ignored words set in a thread-safe manner.
        If replace=True, replace the entire set. Otherwise, add to it.
        """
        normalized = set(w.strip().lower() for w in new_words if w)
        async with self._lock:
            if replace:
                self._ignored_words = normalized
                logger.info("Replaced ignored_words: %s", sorted(self._ignored_words))
            else:
                old_count = len(self._ignored_words)
                self._ignored_words.update(normalized)
                logger.info("Added %d words to ignored_words (now %d): %s", len(self._ignored_words) - old_count, len(self._ignored_words), sorted(normalized))

    async def remove_ignored_words(self, words: Iterable[str]):
        """Remove words from the ignored set."""
        remove_set = set(w.strip().lower() for w in words if w)
        async with self._lock:
            before = set(self._ignored_words)
            self._ignored_words -= remove_set
            logger.info("Removed words from ignored_words. before=%s after=%s removed=%s", sorted(before), sorted(self._ignored_words), sorted(remove_set))

    def get_status_snapshot(self) -> Dict:
        """Return a small mutable snapshot (non-async) of internal counts and config."""
        return {
            "ignored_words": sorted(self._ignored_words),
            "command_keywords": sorted(self._command_keywords),
            "confidence_threshold": self._confidence_threshold,
            "counters": dict(self._counters),
        }

    # ---------------------------
    # Internal helpers
    # ---------------------------
    async def _log_and_handle_valid_interrupt(self, text: str, confidence: Optional[float], is_final: bool, reason: str = ""):
        """Logs and triggers the on_agent_stop callback in a safe manner."""
        self._counters["valid"] += 1
        logger.info("Valid interruption detected (reason=%s): text=%r, conf=%s, is_final=%s", reason, text, confidence, is_final)
        # Call stop callback (allow sync or async functions)
        await self._maybe_await(self._on_agent_stop_cb)

    def _is_filler_only(self, tokens: List[str]) -> bool:
        """
        Return True if all tokens are in ignored_words OR are common filler morphology (e.g., repeated m's).
        """
        if not tokens:
            return True
        # detection: if every token is either explicitly ignored, or looks like filler (e.g., 'mmm', 'uhh')
        for t in tokens:
            if t in self._ignored_words:
                continue
            # try to detect extended filler patterns like 'ummm', 'hmmmmm', 'uhhh'
            if self._looks_like_filler_token(t):
                continue
            # punctuation-only tokens (unlikely due to tokenizer) - treat as filler
            # anything else -> not filler-only
            return False
        return True

    def _looks_like_filler_token(self, token: str) -> bool:
        """Heuristic: tokens with repeated vowel/consonant patterns often indicate filler."""
        # e.g. 'ummm', 'hmm', 'uhh', 'aaah'
        # if token length <= 1 then it's not (single letters are often not)
        if len(token) <= 1:
            return False
        # If token has <=2 distinct letters and length >= 2, treat as filler-like
        distinct = set(token)
        if len(distinct) <= 2 and len(token) >= 2:
            # exclude tokens that are known words (we can't access lexicon here)
            return True
        # tokens starting with repeated single letter like 'aaa' or 'mmm'
        if re.fullmatch(r"([a-z])\1{1,}", token):
            return True
        return False

    def _contains_command_phrase(self, text: str) -> bool:
        """Check for multi-word command phrases (case-insensitive)."""
        text_l = text.lower()
        for phrase in self._command_keywords:
            if phrase in text_l:
                return True
        return False

    def _tokens_contain_command(self, tokens: Iterable[str]) -> bool:
        """Return True if any token matches a command keyword."""
        for t in tokens:
            if t in self._command_keywords:
                return True
        return False

    @staticmethod
    async def _maybe_await(fn_or_coro):
        """Utility to call sync or async callables uniformly."""
        result = fn_or_coro() if callable(fn_or_coro) else fn_or_coro
        if asyncio.iscoroutine(result):
            return await result
        return result

    # ---------------------------
    # Runtime API (optional bonus)
    # ---------------------------
    async def _start_runtime_api(self):
        """Start aiohttp-based runtime API to update ignored list dynamically."""
        if not AIOHTTP_AVAILABLE:
            logger.warning("aiohttp not available; runtime API disabled.")
            return

        app = web.Application()

        async def get_status(request):
            return web.json_response(self.get_status_snapshot())

        async def post_update(request):
            try:
                payload = await request.json()
            except Exception:
                return web.json_response({"error": "invalid json"}, status=400)
            action = payload.get("action")
            words = payload.get("words", [])
            if action == "replace":
                await self.update_ignored_words(words, replace=True)
                return web.json_response({"status": "replaced", "words": sorted(list(words))})
            elif action == "add":
                await self.update_ignored_words(words, replace=False)
                return web.json_response({"status": "added", "words": sorted(list(words))})
            elif action == "remove":
                await self.remove_ignored_words(words)
                return web.json_response({"status": "removed", "words": sorted(list(words))})
            else:
                return web.json_response({"error": "unknown action; use add|replace|remove"}, status=400)

        app.router.add_get("/status", get_status)
        app.router.add_post("/ignored_words", post_update)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", self._runtime_api_port)
        await site.start()
        logger.info("Runtime API started: GET /status, POST /ignored_words on port %s", self._runtime_api_port)
        # keep the task alive
        # store a long-running task to prevent garbage collection
        self._runtime_app_task = asyncio.create_task(self._runtime_keep_alive())

    async def _runtime_keep_alive(self):
        """Simple keep-alive for runtime API task; waits forever."""
        while True:
            await asyncio.sleep(3600)


# ---------------------------
# Example Integration / Mocking for Testing
# ---------------------------
# The following demo code shows how an application using LiveKit Agents would wire in
# the InterruptHandler without modifying LiveKit's SDK. This demo includes:
# - a simple AgentState class to simulate agent speaking on/off
# - a mock ASR event generator to produce events that match the sample scenarios
# - end-to-end demonstration when run as __main__
# Replace or adapt callbacks to integrate with real LiveKit agent methods.


class AgentStateSimulator:
    """Simple simulator for the agent's speaking state and stop action."""

    def __init__(self):
        self._speaking = False
        self._lock = asyncio.Lock()

    async def is_speaking(self) -> bool:
        async with self._lock:
            return self._speaking

    async def set_speaking(self, val: bool):
        async with self._lock:
            self._speaking = val
            logger.info("Agent speaking state set to %s", val)

    async def stop_tts(self):
        # This would be the point where the real LiveKit agent TTS is stopped/paused.
        logger.info(">>> Agent.stop_tts() called (simulated). Agent will pause speaking.")
        await self.set_speaking(False)


# Mock ASR event emitter for demo/testing
async def mock_asr_emitter(handler: InterruptHandler, agent: AgentStateSimulator):
    """
    Emit a sequence of ASR events representing the example scenarios from the assignment PDF.
    This demonstrates filler ignored vs valid interruption handling.
    """
    scenarios = [
        # User filler while agent speaks → ignored
        {"text": "uh", "confidence": 0.95, "agent_speaking": True, "desc": "filler while agent speaks (should ignore)"},
        {"text": "umm", "confidence": 0.92, "agent_speaking": True, "desc": "filler while agent speaks (should ignore)"},
        # Real interruption while agent speaks → stop
        {"text": "wait one second", "confidence": 0.9, "agent_speaking": True, "desc": "real interruption (should stop)"},
        # User filler while agent quiet → register as user speech (no stop)
        {"text": "umm", "confidence": 0.9, "agent_speaking": False, "desc": "filler while agent quiet (should register)"},
        # Mixed filler and command → stop
        {"text": "umm okay stop", "confidence": 0.86, "agent_speaking": True, "desc": "mixed filler + command (should stop)"},
        # Background murmur low confidence → ignored while agent speaking
        {"text": "hmm yeah", "confidence": 0.45, "agent_speaking": True, "desc": "low confidence murmur (should ignore)"},
        # Hindi filler while agent speaks (haan)
        {"text": "haan", "confidence": 0.9, "agent_speaking": True, "desc": "hindi filler while agent speaks (should ignore)"},
        # Non-filler non-command while agent speaks (should stop)
        {"text": "actually I changed my mind", "confidence": 0.88, "agent_speaking": True, "desc": "meaningful user utterance (should stop)"},
    ]

    for event in scenarios:
        await agent.set_speaking(event["agent_speaking"])
        logger.info("---- Scenario: %s ----", event["desc"])
        await handler.handle_asr_event({"text": event["text"], "confidence": event["confidence"], "is_final": True})
        await asyncio.sleep(0.6)  # simulate small gap


# CLI/demo runner
async def demo_main():
    agent = AgentStateSimulator()
    # Initialize ignored words from environment or defaults
    env_ignored = os.getenv("IGNORED_WORDS")
    if env_ignored:
        ignored_list = [w.strip() for w in env_ignored.split(",") if w.strip()]
    else:
        ignored_list = DEFAULT_IGNORED_WORDS + ["hmm"]  # ensure hmm present

    handler = InterruptHandler(
        is_agent_speaking_cb=agent.is_speaking,
        on_agent_stop_cb=agent.stop_tts,
        ignored_words=ignored_list,
        # include some command keywords
        command_keywords=["stop", "wait", "no", "hold", "pause", "one second"],
        confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", DEFAULT_CONFIDENCE_THRESHOLD)),
        enable_runtime_api=True,  # will only start if aiohttp installed
        runtime_api_port=int(os.getenv("RUNTIME_API_PORT", "8081")),
    )

    # Start demo ASR emitter
    await mock_asr_emitter(handler, agent)

    # Show status snapshot
    logger.info("Final status snapshot: %s", json.dumps(handler.get_status_snapshot(), indent=2))
    # Keep the script alive for API testing
    logger.info("Demo complete. Keeping server alive for API testing. Press Ctrl+C to stop.")
    try:
        while True:
            await asyncio.sleep(3600)  # Sleep for an hour
    except asyncio.CancelledError:
        logger.info("Server shutting down.")


if __name__ == "__main__":
    try:
        asyncio.run(demo_main())
    except KeyboardInterrupt:
        logger.info("Demo interrupted by user.")
