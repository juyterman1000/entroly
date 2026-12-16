"""Local numerical and formatting helpers; provider proxy transport is retired."""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable
from typing import Any

from .tokens import count_tokens

logger = logging.getLogger("entroly.proxy")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using default %s", name, raw, default)
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using default %s", name, raw, default)
        return default


_HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}

# Response metadata a provider's client reads: the request id a support case
# needs, and the rate-limit and retry headers its backoff and usage displays
# depend on. The proxy rebuilds every response, and it used to send none of
# these back (see tests/test_proxy_provider_response_semantics.py).
_PROVIDER_RESPONSE_HEADERS = frozenset({
    "request-id",
    "x-request-id",
    "retry-after",
    "retry-after-ms",
    "x-should-retry",
})
_PROVIDER_RESPONSE_PREFIXES = ("anthropic-", "openai-", "x-ratelimit-", "x-goog-")


def _provider_response_headers(headers: Any) -> dict[str, str]:
    """The upstream response headers to hand back to the client.

    Only provider metadata is copied. Framing headers (content-length,
    content-encoding, transfer-encoding) describe the upstream bytes, which
    the proxy may have re-encoded, and cookies stay with the proxy.
    """
    kept: dict[str, str] = {}
    try:
        items = headers.items()
    except AttributeError:
        return kept
    for name, value in items:
        lower = str(name).lower()
        if lower in _PROVIDER_RESPONSE_HEADERS or lower.startswith(_PROVIDER_RESPONSE_PREFIXES):
            kept[lower] = value
    return kept

_COMMON_PROVIDER_HEADERS = {
    "accept",
    "accept-language",
    "content-type",
    "traceparent",
    "tracestate",
    "baggage",
    "user-agent",
}

_CERT_ENV_VARS = ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "NODE_EXTRA_CA_CERTS")
_AUTH_SCHEMES_REQUIRING_CREDENTIALS = frozenset({"bearer", "basic", "token"})


def _has_meaningful_auth_value(name: str, value: str) -> bool:
    """Return whether an inbound auth header contains usable credentials.

    Some custom-provider clients emit an empty value such as ``Bearer `` when
    authentication is optional. Forwarding that malformed value causes HTTP
    clients to reject the request before it reaches an unauthenticated local
    upstream. Empty credentials are dropped; valid credentials are preserved.
    """
    normalized = str(value).strip()
    if not normalized:
        return False
    if name.lower() != "authorization":
        return True
    scheme, separator, credentials = normalized.partition(" ")
    if scheme.lower() in _AUTH_SCHEMES_REQUIRING_CREDENTIALS:
        return bool(separator and credentials.strip())
    return True


# ── Privacy utilities ───────────────────────────────────────────────────

# Patterns that indicate secrets/credentials in user queries
_SECRET_PATTERNS = re.compile(
    r"(sk-[a-zA-Z0-9]{20,}|"           # OpenAI keys
    r"ghp_[a-zA-Z0-9]{36}|"            # GitHub PATs
    r"AKIA[0-9A-Z]{16}|"               # AWS access keys
    r"password\s*[:=]\s*\S+|"          # password assignments
    r"secret\s*[:=]\s*\S+|"            # secret assignments
    r"api[_-]?key\s*[:=]\s*\S+)",      # api key assignments
    re.IGNORECASE,
)


def _query_can_rank_context(user_message: str) -> bool:
    """True when the message has a term that can rank repository context."""
    from .engine import _query_terms, qccr_can_condition

    return bool(_query_terms(user_message)) or qccr_can_condition(user_message)


def _sanitize_query(query: str, max_len: int = 200) -> str:
    """Sanitize a user query for safe storage/display.

    - Truncates to max_len characters
    - Redacts anything that looks like a secret or credential
    """
    truncated = query[:max_len]
    return _SECRET_PATTERNS.sub("[REDACTED]", truncated)


def _safe_preview(content: str, max_chars: int = 30) -> str:
    """Generate a privacy-safe preview of code content.

    Returns only the first line's structural signature (def/class/import),
    never raw variable values or string literals.
    """
    if not content:
        return ""
    first_line = content.split("\n", 1)[0].strip()
    # Only show structural keywords, not values
    for prefix in ("def ", "class ", "import ", "from ", "async def ", "#"):
        if first_line.startswith(prefix):
            return first_line[:max_chars] + ("..." if len(first_line) > max_chars else "")
    # For non-structural lines, show only the shape (no values)
    return f"[{len(content)} chars, {content.count(chr(10)) + 1} lines]"


def _content_to_text(content: Any) -> str:
    """Best-effort text extraction from provider message content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            text = _content_to_text(item)
            if text:
                parts.append(text)
        return " ".join(parts)
    if isinstance(content, dict):
        for key in ("text", "content", "input"):
            value = content.get(key)
            if isinstance(value, (str, list, dict)):
                text = _content_to_text(value)
                if text:
                    return text
        parts = content.get("parts")
        if isinstance(parts, list):
            return _content_to_text(parts)
        return ""
    return str(content)


def _entroly_tags_to_headers(tags: dict[str, str]) -> dict[str, str]:
    """Convert safe control-plane tags to bounded response headers."""
    headers: dict[str, str] = {}
    for key, value in tags.items():
        if not key.startswith("entroly_"):
            continue
        name = "X-Entroly-" + key.removeprefix("entroly_").replace("_", "-").title()
        safe = str(value).replace("\r", " ").replace("\n", " ").strip()
        headers[name] = safe[:512]
    return headers


def _estimate_message_tokens(messages: Any) -> int:
    """Local token estimate for OpenAI/Anthropic message arrays.

    This counted whitespace-separated words and scaled by 4/3, which returns 1
    for any text without spaces: minified JSON, CJK, base64 payloads. Those are
    ordinary agent traffic, and this number is the baseline the proxy reports
    savings estimates against. The o200k count is not provider-billed usage;
    without its verified local asset, count_tokens uses a character heuristic.
    """
    if not isinstance(messages, list):
        return 0
    return sum(
        count_tokens(_content_to_text(msg.get("content", "")))
        for msg in messages
        if isinstance(msg, dict)
    )


# ── Resilience primitives ────────────────────────────────────────────


class _CircuitBreaker:
    """SIRS-inspired circuit breaker: open after N consecutive failures,
    half-open after cooldown period, close on success.

    Inspired by the refractory period in SIRS epidemic routing models.
    """

    def __init__(self, failure_threshold: int = 3, cooldown_s: float = 30.0):
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._consecutive_failures = 0
        self._last_failure_time = 0.0
        self._state = "closed"  # closed | open | half_open
        self._lock = threading.Lock()

    def allow_request(self) -> bool:
        with self._lock:
            if self._state == "closed":
                return True
            if self._state == "open":
                if time.time() - self._last_failure_time > self.cooldown_s:
                    self._state = "half_open"
                    return True  # allow one probe request
                return False
            return True  # half_open: allow the probe

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._state = "closed"

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            self._last_failure_time = time.time()
            if self._consecutive_failures >= self.failure_threshold:
                self._state = "open"

    @property
    def state(self) -> str:
        with self._lock:
            return self._state


class _TokenBucket:
    """Token bucket rate limiter.

    Standard token bucket rate limiter.
    """

    def __init__(self, capacity: float, refill_per_second: float):
        self.capacity = capacity
        self.tokens = capacity
        self.refill_rate = refill_per_second
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def try_consume(self, cost: float = 1.0) -> bool:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
            self._last_refill = now
            if self.tokens >= cost:
                self.tokens -= cost
                return True
            return False


class _WelfordStats:
    """Welford's online algorithm for streaming mean/variance.

    Tracks pipeline latency without storing all samples.
    """

    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self._m2 = 0.0

    def add(self, x: float) -> None:
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self._m2 += delta * delta2

    @property
    def variance(self) -> float:
        if self.count < 2:
            return 0.0
        return self._m2 / (self.count - 1)

    @property
    def stddev(self) -> float:
        return math.sqrt(self.variance)

    def to_dict(self) -> dict:
        return {
            "count": self.count,
            "mean_ms": round(self.mean, 2),
            "stddev_ms": round(self.stddev, 2),
        }


def _parse_retry_after(raw: str | None) -> float | None:
    """Parse the upstream Retry-After header per RFC 7231 §7.1.3.

    Returns the cooldown in seconds, or None if the header is absent or
    unparseable. Accepts both forms permitted by the spec:
      1. Integer seconds: ``Retry-After: 30``
      2. HTTP-date:       ``Retry-After: Wed, 21 Oct 2026 07:28:00 GMT``

    Negative or zero values are normalized to 0 (already-elapsed cooldown).
    Returning None signals to the caller "no upstream signal — fall back
    to client-side policy" rather than guessing a value.
    """
    if raw is None:
        return None
    raw = raw.strip()
    if not raw:
        return None
    # Form 1: delta-seconds.
    try:
        secs = float(raw)
        return max(0.0, secs)
    except ValueError:
        pass
    # Form 2: HTTP-date. Use stdlib parser; both RFC 1123 and obsolete
    # RFC 850 formats are supported by parsedate_to_datetime.
    try:
        from email.utils import parsedate_to_datetime
        target = parsedate_to_datetime(raw)
        if target is None:
            return None
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc) if target.tzinfo else datetime.utcnow()
        delta = (target - now).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError, OverflowError):
        return None


def _dp_round(value: int, granularity: int = 100) -> int:
    """Deterministic count bucketing, not differential privacy.

    This is a numerical helper only; rounding does not establish a privacy guarantee.

    For example, _dp_round(41237, 100) → 41200.  An adversary cannot
    distinguish a 41,200-token codebase from a 41,299-token one.
    """
    if value <= 0:
        return 0
    return (value // granularity) * granularity


# ── Progressive Conversation Compression ──────────────────────────────────


def _scored_role(content: Any, envelope_role: str) -> str:
    """The role the progressive scorer should see for this content.

    Anthropic carries tool results inside a ``role="user"`` message. The
    scorer keys on role and holds every user turn verbatim, so a conversation
    whose bulk is tool output is scored as untouchable user text and nothing
    is compressed. The envelope is a transport detail; the blocks say what the
    message actually is.
    """
    if not isinstance(content, list):
        return envelope_role
    kinds = {
        block.get("type") for block in content if isinstance(block, dict)
    }
    if kinds and kinds <= {"tool_result"}:
        return "tool"
    return envelope_role


def _compress_content_blocks(content: list, compress: Callable[[str], str]) -> list:
    """Compress the text inside provider content blocks, preserving structure.

    ``tool_use`` is deliberately untouched: its ``input`` is the structured
    argument object the provider parses, and rewriting it would corrupt the
    call rather than shorten it. Identity fields such as ``tool_use_id`` and
    ``type`` are carried through unchanged for the same reason.

    ``thinking`` and ``redacted_thinking`` blocks are untouched too. Anthropic
    signs them and requires them back exactly as generated -- they cannot be
    edited or partly dropped, and a rebuilt one is rejected with a 400 -- so
    compressing their text turned a long-context request into a failed one.
    They fall through to the pass-through branch below.
    """
    out: list = []
    for block in content:
        if not isinstance(block, dict):
            out.append(block)
            continue
        kind = block.get("type")
        if kind == "text" and isinstance(block.get("text"), str):
            rewritten = dict(block)
            rewritten["text"] = compress(block["text"])
            out.append(rewritten)
        elif kind == "tool_result":
            inner = block.get("content")
            rewritten = dict(block)
            if isinstance(inner, str):
                rewritten["content"] = compress(inner)
            elif isinstance(inner, list):
                rewritten["content"] = _compress_content_blocks(inner, compress)
            out.append(rewritten)
        else:
            out.append(block)
    return out


def compress_conversation_messages(
    messages: list[dict],
    context_window: int = 128_000,
) -> list[dict]:
    """Apply progressive multi-resolution compression to conversation messages.

    Uses the Rust Causal Information DAG Pruner to surgically compress
    tool calls, tool results, and thinking blocks while preserving user
    and assistant messages.  Triggered when context utilization > 70%.

    Returns a new messages list with compressed content where appropriate.
    """
    if not messages:
        return messages

    # Estimate utilization (rough: 4 chars ≈ 1 token)
    total_chars = sum(
        len(_content_to_text(m.get("content", "")))
        for m in messages
        if isinstance(m, dict)
    )
    total_tokens_est = total_chars // 4
    utilization = total_tokens_est / max(context_window, 1)

    if utilization < 0.70:
        return messages  # no compression needed

    try:
        import json as _json

        from entroly_core import py_compress_block, py_progressive_thresholds

        # Build block descriptors for Rust
        blocks = []
        for i, msg in enumerate(messages):
            raw_content = msg.get("content", "")
            content = _content_to_text(raw_content)
            role = _scored_role(raw_content, msg.get("role", "user"))
            tool_name = msg.get("name") or msg.get("tool_name")
            token_count = count_tokens(content)
            blocks.append({
                "index": i,
                "role": role,
                "content": content,
                "token_count": token_count,
                "tool_name": tool_name,
                "timestamp": float(i),
            })

        recency_cutoff = max(0, len(blocks) - 6)
        result_json = py_progressive_thresholds(blocks, utilization, recency_cutoff)
        assignments = _json.loads(result_json)

        # Apply compression
        compressed = []
        for i, msg in enumerate(messages):
            resolution = "verbatim"
            for a in assignments:
                if int(a["index"]) == i:
                    resolution = a["resolution"]
                    break

            if resolution == "verbatim":
                compressed.append(msg)
            else:
                content = msg.get("content", "")
                role = msg.get("role", "user")
                tool_name = msg.get("name") or msg.get("tool_name")

                if isinstance(content, list):
                    # Block-list content used to bail here, which made this a
                    # silent no-op for every Anthropic request: the resolution
                    # was decided on flattened text above and then discarded
                    # because the raw content was not a str.
                    scored = _scored_role(content, role)
                    new_msg = dict(msg)
                    new_msg["content"] = _compress_content_blocks(
                        content,
                        lambda text: py_compress_block(
                            scored,
                            text,
                            count_tokens(text),
                            resolution,
                            tool_name,
                        ),
                    )
                    compressed.append(new_msg)
                    continue

                if not isinstance(content, str):
                    compressed.append(msg)
                    continue
                token_count = count_tokens(content)

                new_content = py_compress_block(
                    role, content, token_count, resolution, tool_name
                )
                new_msg = dict(msg)
                new_msg["content"] = new_content
                compressed.append(new_msg)

        return compressed
    except ImportError:
        return messages  # Rust not available, pass through
    except Exception:
        return messages


def _hierarchy_seed_ids(selected: list[dict[str, Any]]) -> list[str] | None:
    """Engine fragment ids to seed the hierarchy with, or ``None`` to stay flat.

    Query-conditioned selection returns one synthetic fragment per file whose
    ``id`` is ``qccr::<source>``. The engine's fragment store has never held
    such an id, so seeding the hierarchy with it matched nothing and the
    renderer returned level 1 alone: an alphabetical file listing, identical
    for every query. Measured on this repository, a question about
    ``handle_proxy`` ranked ``entroly/proxy.py`` first and then injected the
    same 500-token listing as "Write a haiku about autumn".

    The stored fragments behind a synthetic one (``source_fragment_ids``) are
    not a substitute. They are every chunk of the file in file order, and the
    hierarchy renders seeds in order until the budget is spent: for the same
    question it rendered chunks 0-5 of ``entroly/proxy.py`` while
    ``handle_proxy`` is defined in chunk 11. The synthetic fragment's own
    ``content`` is the query-conditioned excerpt -- it did contain
    ``handle_proxy`` -- so a selection of synthetic fragments is rendered
    flat, exactly as the ranker produced it.
    """
    seeds: list[str] = []
    for fragment in selected:
        if not isinstance(fragment, dict):
            continue
        own = str(fragment.get("id") or fragment.get("fragment_id") or "")
        if own.startswith("qccr::"):
            return None
        if own and own not in seeds:
            seeds.append(own)
    return seeds


def _hierarchy_is_overview_only(hcc_result: dict[str, Any]) -> bool:
    """True when the hierarchy carries a file listing and nothing else."""
    if hcc_result.get("level3_fragments") or hcc_result.get("level2_cluster"):
        return False
    return not (
        int(hcc_result.get("level2_tokens", 0) or 0)
        or int(hcc_result.get("level3_tokens", 0) or 0)
    )


def _extract_text_from_sse(raw_bytes: bytes) -> str:
    """Extract assistant text content from SSE stream bytes.

    Handles OpenAI, Anthropic, and Gemini SSE formats.
    Returns concatenated text content for confusion pattern analysis.
    """
    text_parts = []
    try:
        text = raw_bytes.decode("utf-8", errors="replace")
        for line in text.split("\n"):
            line = line.strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            try:
                data = json.loads(data_str)
            except (json.JSONDecodeError, ValueError):
                continue
            # OpenAI format: choices[0].delta.content
            for choice in data.get("choices", []):
                delta = choice.get("delta", {})
                if "content" in delta and delta["content"]:
                    text_parts.append(delta["content"])
            # Anthropic format: content_block.text or delta.text
            if data.get("type") == "content_block_delta":
                delta = data.get("delta", {})
                if "text" in delta:
                    text_parts.append(delta["text"])
            # Gemini format: candidates[0].content.parts[0].text
            for candidate in data.get("candidates", []):
                for part in candidate.get("content", {}).get("parts", []):
                    if "text" in part:
                        text_parts.append(part["text"])
    except Exception:
        pass
    return "".join(text_parts)


def _extract_logprobs_from_sse(
    raw_bytes: bytes,
) -> tuple[list[float], list[str]]:
    """Extract per-token logprobs + token text from SSE stream bytes.

    Builds on the established result that logprobs from a single generation
    pass carry direct uncertainty information at zero extra API cost.

    Read here from the SSE stream as it arrives, so the signal costs no
    second pass and no buffering of the full response.

    Handles OpenAI format: choices[0].logprobs.content[i].{logprob, token}

    Returns:
        (logprobs, token_texts) — aligned lists.
        Empty lists if logprobs not present in the stream.
    """
    logprobs: list[float] = []
    token_texts: list[str] = []
    try:
        text = raw_bytes.decode("utf-8", errors="replace")
        for line in text.split("\n"):
            line = line.strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            try:
                data = json.loads(data_str)
            except (json.JSONDecodeError, ValueError):
                continue
            # OpenAI streaming format:
            # choices[0].logprobs.content[i].{token, logprob}
            for choice in data.get("choices", []):
                lp_obj = choice.get("logprobs")
                if not lp_obj or not isinstance(lp_obj, dict):
                    continue
                content = lp_obj.get("content")
                if not content or not isinstance(content, list):
                    continue
                for item in content:
                    if isinstance(item, dict):
                        tok = item.get("token", "")
                        lp = item.get("logprob")
                        if lp is not None and tok:
                            logprobs.append(float(lp))
                            token_texts.append(str(tok))
    except Exception:
        pass
    return logprobs, token_texts



def _looks_like_structured_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return False
    try:
        json.loads(stripped)
        return True
    except Exception:
        return False


def _host_without_port(value: str | None) -> str:
    if not value:
        return ""
    parsed = value.strip()
    if parsed.startswith("[") and "]" in parsed:
        return parsed[1:parsed.index("]")]
    if parsed.count(":") == 1:
        return parsed.rsplit(":", 1)[0]
    return parsed


def _port_from_host(value: str | None) -> int | None:
    if not value:
        return None
    parsed = value.strip()
    if parsed.startswith("[") and "]" in parsed:
        suffix = parsed[parsed.index("]") + 1:]
        return int(suffix[1:]) if suffix.startswith(":") and suffix[1:].isdigit() else None
    if parsed.count(":") == 1:
        port = parsed.rsplit(":", 1)[1]
        return int(port) if port.isdigit() else None
    return None


def _is_loopback_host(value: str | None) -> bool:
    host = _host_without_port(value).lower()
    if host in {"localhost", "test", "testserver"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class ProviderProxyRemovedError(RuntimeError):
    """Provider forwarding is outside the local-computation boundary."""


class PromptCompilerProxy:
    """Retired compatibility name. Construction fails before inspecting input."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise ProviderProxyRemovedError("Provider proxy transport has been removed")


def create_proxy_app(*args: Any, **kwargs: Any) -> Any:
    """Reject all attempts to create a provider-forwarding service."""
    raise ProviderProxyRemovedError("Provider proxy transport has been removed")


def _http_client_kwargs() -> dict[str, Any]:
    raise ProviderProxyRemovedError("Provider proxy transport has been removed")
