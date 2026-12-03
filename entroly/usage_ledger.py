"""Durable provider-usage and spend ledger.

The ledger stores provider-reported token categories, not inferred savings. Costs
are represented as integer microdollars to avoid floating-point accounting
drift. Every request id is idempotent, and SQLite WAL provides transactional
cross-process durability for gateway and dashboard readers.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP, InvalidOperation
from pathlib import Path
from typing import Any, Iterator, Mapping


@dataclass(frozen=True, slots=True)
class TokenUsage:
    uncached_input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    # How many of ``cache_write_tokens`` the provider reported as 1-hour TTL
    # writes, which bill above 5-minute writes. ``None`` when the provider did
    # not say; accounting then assumes the dearer TTL for every write.
    cache_write_1h_tokens: int | None = None

    def __post_init__(self) -> None:
        # Public SDK callers can construct TokenUsage directly, bypassing the
        # provider parser. Validate and normalize those inputs too, or
        # nonfinite/fractional counters can poison durable cost calculations.
        for field_name in ("uncached_input_tokens", "cache_read_tokens",
                           "cache_write_tokens", "output_tokens"):
            value = getattr(self, field_name)
            if value is None:
                raise ValueError("token usage must be a finite nonnegative integer")
            object.__setattr__(self, field_name, _int(value))
        if self.cache_write_1h_tokens is not None:
            one_hour = _int(self.cache_write_1h_tokens)
            if one_hour > self.cache_write_tokens:
                raise ValueError("1-hour cache writes must lie within cache writes")
            object.__setattr__(self, "cache_write_1h_tokens", one_hour)

    @property
    def total_input_tokens(self) -> int:
        return (
            self.uncached_input_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class UsagePricing:
    """USD per one million tokens, supplied from an auditable catalog."""

    input_per_million: Decimal
    output_per_million: Decimal
    cache_read_per_million: Decimal
    cache_write_per_million: Decimal | None = None
    source: str = "explicit"

    @classmethod
    def from_values(
        cls,
        *,
        input_per_million: str | int | float,
        output_per_million: str | int | float,
        cache_read_per_million: str | int | float,
        cache_write_per_million: str | int | float | None = None,
        source: str = "explicit",
    ) -> "UsagePricing":
        def parse_rate(value: str | int | float, field: str) -> Decimal:
            try:
                result = Decimal(str(value))
            except (InvalidOperation, TypeError, ValueError) as exc:
                raise ValueError(f"{field} must be a finite nonnegative rate") from exc
            if not result.is_finite() or result < 0:
                raise ValueError(f"{field} must be a finite nonnegative rate")
            return result

        return cls(
            input_per_million=parse_rate(input_per_million, "input_per_million"),
            output_per_million=parse_rate(output_per_million, "output_per_million"),
            cache_read_per_million=parse_rate(cache_read_per_million, "cache_read_per_million"),
            cache_write_per_million=(
                None
                if cache_write_per_million is None
                else parse_rate(cache_write_per_million, "cache_write_per_million")
            ),
            source=source,
        )

    def __post_init__(self) -> None:
        # Nonfinite rates must never enter the durable cost ledger. NaN
        # comparisons raise InvalidOperation, while Infinity otherwise passes
        # the nonnegative guard and poisons dollar calculations.
        for field_name in ("input_per_million", "output_per_million",
                           "cache_read_per_million", "cache_write_per_million"):
            rate = getattr(self, field_name)
            if rate is None:
                continue
            try:
                checked = Decimal(str(rate))
            except (InvalidOperation, TypeError, ValueError) as exc:
                raise ValueError("pricing rates must be finite and nonnegative") from exc
            if not checked.is_finite() or checked < 0:
                raise ValueError("pricing rates must be finite and nonnegative")
            # Direct dataclass construction must honor its Decimal contract;
            # otherwise floats pass validation and crash _micro_cost later.
            object.__setattr__(self, field_name, checked)

    @property
    def cache_write_rate(self) -> Decimal:
        if self.cache_write_per_million is None:
            return self.input_per_million
        return self.cache_write_per_million


@dataclass(frozen=True, slots=True)
class UsagePricingCatalog:
    """Validated model pricing keyed by provider:model."""

    entries: Mapping[str, UsagePricing]
    source: str

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, Any],
        *,
        default_source: str = "explicit-catalog",
    ) -> "UsagePricingCatalog":
        source = str(payload.get("source") or default_source).strip()
        if not source:
            raise ValueError("pricing catalog source is required")
        models = payload.get("models")
        if not isinstance(models, Mapping) or not models:
            raise ValueError("pricing catalog requires a non-empty models mapping")

        entries: dict[str, UsagePricing] = {}
        for raw_key, raw_rates in models.items():
            key = str(raw_key).strip()
            provider, separator, model = key.partition(":")
            if not separator or not provider or not model:
                raise ValueError(
                    "pricing keys must use the provider:model form"
                )
            if not isinstance(raw_rates, Mapping):
                raise ValueError(f"pricing entry {key!r} must be an object")
            required = {
                "input_per_million",
                "output_per_million",
                "cache_read_per_million",
            }
            missing = required - set(raw_rates)
            if missing:
                raise ValueError(
                    f"pricing entry {key!r} is missing {sorted(missing)}"
                )
            normalized_key = f"{provider.lower()}:{model}"
            if normalized_key in entries:
                raise ValueError(f"duplicate pricing entry {normalized_key!r}")
            entries[normalized_key] = UsagePricing.from_values(
                input_per_million=raw_rates["input_per_million"],
                output_per_million=raw_rates["output_per_million"],
                cache_read_per_million=raw_rates["cache_read_per_million"],
                cache_write_per_million=raw_rates.get(
                    "cache_write_per_million"
                ),
                source=f"{source}:{normalized_key}",
            )
        return cls(entries=entries, source=source)

    @classmethod
    def from_file(cls, path: str | Path) -> "UsagePricingCatalog":
        catalog_path = Path(path)
        try:
            payload = json.loads(catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"cannot load pricing catalog {catalog_path}: {exc}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise ValueError("pricing catalog root must be an object")
        return cls.from_mapping(
            payload,
            default_source=f"file:{catalog_path}",
        )

    def resolve(self, provider: str, model: str) -> UsagePricing | None:
        provider_key = provider.lower().strip()
        return self.entries.get(
            f"{provider_key}:{model}"
        ) or self.entries.get(f"{provider_key}:*")


@dataclass(frozen=True, slots=True)
class UsageEvent:
    request_id: str
    provider: str
    model: str
    usage: TokenUsage
    cost_micro_usd: int
    cache_savings_micro_usd: int
    occurred_at: float = field(default_factory=time.time)
    team: str = ""
    tool: str = ""
    project: str = ""
    conversation_id: str = ""
    pricing_source: str = "explicit"
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # Catalog-priced uncached baseline minus catalog-priced input cost.
    cache_delta_micro_usd: int | None = None


def _int(value: Any) -> int:
    """Parse provider-reported counters without manufacturing zero spend.

    Missing fields in partial streaming updates are zero. *Present but invalid*
    fields must be rejected: silently converting Infinity, NaN, negative or
    fractional values to zero creates an apparently priced but false receipt.
    """
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        raise ValueError("provider token count must be a finite nonnegative integer")
    try:
        number = Decimal(str(value))
    except (TypeError, ValueError, InvalidOperation) as exc:
        raise ValueError("provider token count must be a finite nonnegative integer") from exc
    if (not number.is_finite() or number < 0
            or number != number.to_integral_value() or number > 2**63 - 1):
        raise ValueError("provider token count must be a finite nonnegative integer")
    return int(number)


def _gemini_output_counts(raw: Mapping[str, Any]) -> tuple[int, int]:
    """Visible candidates and separately billed thinking, never inferred totals."""
    return (
        _int(raw.get("candidatesTokenCount", raw.get("candidates_token_count"))),
        _int(raw.get("thoughtsTokenCount", raw.get("thoughts_token_count"))),
    )


def parse_provider_usage(provider: str, payload: Mapping[str, Any]) -> TokenUsage:
    """Normalize OpenAI, Anthropic, and Gemini usage payloads."""
    provider_key = provider.lower().strip()
    raw = payload.get("usage")
    if not isinstance(raw, Mapping):
        raw = payload.get("usage_metadata")
    if not isinstance(raw, Mapping):
        raw = payload.get("usageMetadata")
    if not isinstance(raw, Mapping):
        raw = payload

    if provider_key in {"openai", "azure_openai", "azure"}:
        if not any(key in raw for key in ("input_tokens", "prompt_tokens", "output_tokens", "completion_tokens")):
            raise ValueError("provider usage has no recognized token counters")
        input_total = _int(raw.get("input_tokens", raw.get("prompt_tokens")))
        output = _int(raw.get("output_tokens", raw.get("completion_tokens")))
        details = raw.get("input_tokens_details", raw.get("prompt_tokens_details"))
        cached = _int(details.get("cached_tokens")) if isinstance(details, Mapping) else 0
        if cached > input_total:
            raise ValueError("provider cache-read tokens cannot exceed total input tokens")
        return TokenUsage(
            uncached_input_tokens=max(0, input_total - cached),
            cache_read_tokens=min(cached, input_total),
            output_tokens=output,
        )

    if provider_key in {"anthropic", "claude"}:
        if not any(key in raw for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")):
            raise ValueError("provider usage has no recognized token counters")
        writes = _int(raw.get("cache_creation_input_tokens"))
        split = raw.get("cache_creation")
        one_hour: int | None = None
        if isinstance(split, Mapping) and (
            "ephemeral_1h_input_tokens" in split or "ephemeral_5m_input_tokens" in split
        ):
            one_hour = min(writes, _int(split.get("ephemeral_1h_input_tokens")))
        return TokenUsage(
            uncached_input_tokens=_int(raw.get("input_tokens")),
            cache_read_tokens=_int(raw.get("cache_read_input_tokens")),
            cache_write_tokens=writes,
            output_tokens=_int(raw.get("output_tokens")),
            cache_write_1h_tokens=one_hour,
        )

    if provider_key in {"google", "gemini", "vertex"}:
        if not any(key in raw for key in (
            "promptTokenCount", "prompt_token_count", "candidatesTokenCount",
            "candidates_token_count", "thoughtsTokenCount", "thoughts_token_count",
        )):
            raise ValueError("provider usage has no recognized token counters")
        input_total = _int(
            raw.get("promptTokenCount", raw.get("prompt_token_count"))
        )
        cached = _int(
            raw.get("cachedContentTokenCount", raw.get("cached_content_token_count"))
        )
        candidates, thoughts = _gemini_output_counts(raw)
        if cached > input_total:
            raise ValueError("provider cache-read tokens cannot exceed total input tokens")
        return TokenUsage(
            uncached_input_tokens=max(0, input_total - cached),
            cache_read_tokens=min(cached, input_total),
            output_tokens=candidates + thoughts,
        )

    raise ValueError(f"unsupported provider usage format: {provider!r}")


def _merged_one_hour(aggregate: TokenUsage, usage: TokenUsage) -> int | None:
    known = [
        value
        for value in (aggregate.cache_write_1h_tokens, usage.cache_write_1h_tokens)
        if value is not None
    ]
    if not known:
        return None
    writes = max(aggregate.cache_write_tokens, usage.cache_write_tokens)
    return min(writes, max(known))


def parse_stream_usage(
    provider: str,
    payload: bytes | str,
) -> TokenUsage | None:
    """Extract cumulative provider usage from an SSE transcript.

    Providers split usage across different events. Component-wise maxima merge
    cumulative counters without double-counting repeated terminal frames.
    """
    text = (
        payload.decode("utf-8", errors="replace")
        if isinstance(payload, bytes)
        else payload
    )
    aggregate = TokenUsage()
    found = False
    is_gemini = provider.lower().strip() in {"google", "gemini", "vertex"}
    gemini_candidates = gemini_thoughts = 0

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        encoded = stripped[5:].strip()
        if not encoded or encoded == "[DONE]":
            continue
        try:
            event = json.loads(encoded)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, Mapping):
            continue

        candidates: list[Mapping[str, Any]] = []
        if isinstance(event.get("usage"), Mapping):
            candidates.append({"usage": event["usage"]})
        if isinstance(event.get("usage_metadata"), Mapping):
            candidates.append({"usage_metadata": event["usage_metadata"]})
        if isinstance(event.get("usageMetadata"), Mapping):
            candidates.append({"usageMetadata": event["usageMetadata"]})
        for container_name in ("message", "response"):
            container = event.get(container_name)
            if isinstance(container, Mapping) and isinstance(
                container.get("usage"), Mapping
            ):
                candidates.append({"usage": container["usage"]})

        for candidate in candidates:
            # A provider may emit an empty usage placeholder before final
            # cumulative counters. It is not a measurement; skip the empty
            # interim frame. Nonempty invalid counters still fail closed.
            if not next(iter(candidate.values())):
                continue
            usage = parse_provider_usage(provider, candidate)
            output_tokens = max(aggregate.output_tokens, usage.output_tokens)
            if is_gemini:
                # Cumulative components may arrive in separate frames. Taking
                # max(candidate + thoughts) loses usage when either is absent
                # from a later frame. Merge each component before adding them.
                candidates_count, thoughts_count = _gemini_output_counts(
                    next(iter(candidate.values()))
                )
                gemini_candidates = max(gemini_candidates, candidates_count)
                gemini_thoughts = max(gemini_thoughts, thoughts_count)
                output_tokens = gemini_candidates + gemini_thoughts
            aggregate = TokenUsage(
                uncached_input_tokens=max(
                    aggregate.uncached_input_tokens,
                    usage.uncached_input_tokens,
                ),
                cache_read_tokens=max(
                    aggregate.cache_read_tokens,
                    usage.cache_read_tokens,
                ),
                cache_write_tokens=max(
                    aggregate.cache_write_tokens,
                    usage.cache_write_tokens,
                ),
                output_tokens=output_tokens,
                cache_write_1h_tokens=_merged_one_hour(aggregate, usage),
            )
            found = True

    return aggregate if found else None


def _micro_cost(tokens: int, rate_per_million: Decimal) -> int:
    # tokens * USD/1M * 1M microUSD/USD == tokens * rate.
    return int(
        (Decimal(tokens) * rate_per_million).quantize(
            Decimal("1"),
            rounding=ROUND_HALF_UP,
        )
    )


def _price_usage_with_cache_delta(
    usage: TokenUsage, pricing: UsagePricing,
) -> tuple[int, int]:
    input_cost = (
        _micro_cost(usage.uncached_input_tokens, pricing.input_per_million)
        + _micro_cost(usage.cache_read_tokens, pricing.cache_read_per_million)
        + _micro_cost(usage.cache_write_tokens, pricing.cache_write_rate)
    )
    output_cost = _micro_cost(usage.output_tokens, pricing.output_per_million)
    uncached_baseline = _micro_cost(usage.total_input_tokens, pricing.input_per_million)
    return input_cost + output_cost, uncached_baseline - input_cost


def price_usage(usage: TokenUsage, pricing: UsagePricing) -> tuple[int, int]:
    """Return cost and the nonnegative per-request savings field."""
    cost, delta = _price_usage_with_cache_delta(usage, pricing)
    return cost, max(0, delta)


class UsageLedger:
    """Transactional, idempotent usage ledger backed by SQLite."""

    _FILTER_COLUMNS = frozenset(
        {"provider", "model", "team", "tool", "project", "conversation_id"}
    )

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.path,
            timeout=30.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._create_schema()

    def _create_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS usage_events (
                request_id TEXT PRIMARY KEY,
                occurred_at REAL NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                team TEXT NOT NULL,
                tool TEXT NOT NULL,
                project TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                uncached_input_tokens INTEGER NOT NULL,
                cache_read_tokens INTEGER NOT NULL,
                cache_write_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                cost_micro_usd INTEGER NOT NULL,
                cache_savings_micro_usd INTEGER NOT NULL,
                pricing_source TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_usage_time
                ON usage_events(occurred_at);
            CREATE INDEX IF NOT EXISTS idx_usage_conversation
                ON usage_events(conversation_id);
            CREATE INDEX IF NOT EXISTS idx_usage_dimensions
                ON usage_events(team, tool, project, provider, model);
            """
        )
        self._conn.commit()

    def _cache_delta_relation(self) -> str:
        table = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'usage_cache_deltas'"
        ).fetchone()
        if table is not None:
            return "usage_cache_deltas"
        return "(SELECT NULL AS request_id, NULL AS cache_delta_micro_usd WHERE 0)"

    @contextmanager
    def _read_cache_deltas(self) -> Iterator[str]:
        # Use one snapshot for table discovery and data selection when another
        # writer might create the signed-delta table during the read.
        with self._lock, self._conn:
            self._conn.execute("BEGIN")
            yield self._cache_delta_relation()

    def record(self, event: UsageEvent) -> bool:
        """Insert once; return False when request_id was already recorded."""
        if not event.request_id:
            raise ValueError("request_id is required")
        row = (
            event.request_id,
            float(event.occurred_at),
            event.provider,
            event.model,
            event.team,
            event.tool,
            event.project,
            event.conversation_id,
            event.usage.uncached_input_tokens,
            event.usage.cache_read_tokens,
            event.usage.cache_write_tokens,
            event.usage.output_tokens,
            event.cost_micro_usd,
            event.cache_savings_micro_usd,
            event.pricing_source,
            json.dumps(
                dict(event.metadata),
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ),
        )
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                INSERT OR IGNORE INTO usage_events VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                row,
            )
            if cursor.rowcount == 1:
                if event.cache_delta_micro_usd is not None:
                    # Defer the schema addition until a signed write so legacy
                    # ledgers can still be inspected on a read-only volume.
                    self._conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS usage_cache_deltas (
                            request_id TEXT PRIMARY KEY
                                REFERENCES usage_events(request_id) ON DELETE CASCADE,
                            cache_delta_micro_usd INTEGER NOT NULL
                        )
                        """
                    )
                    self._conn.execute(
                        "INSERT INTO usage_cache_deltas VALUES (?, ?)",
                        (event.request_id, event.cache_delta_micro_usd),
                    )
                return True
            existing = self._conn.execute(
                f"""
                SELECT e.*, d.cache_delta_micro_usd
                FROM usage_events AS e
                LEFT JOIN {self._cache_delta_relation()} AS d USING (request_id)
                WHERE request_id = ?
                """,
                (event.request_id,),
            ).fetchone()
            if existing is None:
                raise RuntimeError("idempotent usage insert lost its stored row")
            identity = (
                existing["provider"],
                existing["model"],
                existing["team"],
                existing["tool"],
                existing["project"],
                existing["conversation_id"],
                existing["uncached_input_tokens"],
                existing["cache_read_tokens"],
                existing["cache_write_tokens"],
                existing["output_tokens"],
                existing["cost_micro_usd"],
                existing["cache_savings_micro_usd"],
                existing["pricing_source"],
                existing["metadata_json"],
            )
            proposed = (
                event.provider,
                event.model,
                event.team,
                event.tool,
                event.project,
                event.conversation_id,
                event.usage.uncached_input_tokens,
                event.usage.cache_read_tokens,
                event.usage.cache_write_tokens,
                event.usage.output_tokens,
                event.cost_micro_usd,
                event.cache_savings_micro_usd,
                event.pricing_source,
                json.dumps(
                    dict(event.metadata),
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                ),
            )
            old_delta = existing["cache_delta_micro_usd"]
            new_delta = event.cache_delta_micro_usd
            different_delta = (
                old_delta is not None and new_delta is not None and old_delta != new_delta
            )
            if identity != proposed or different_delta:
                raise ValueError(
                    "request_id already has different provider usage"
                )
            return False

    def get(self, request_id: str) -> UsageEvent | None:
        with self._read_cache_deltas() as delta_relation:
            row = self._conn.execute(
                f"""
                SELECT e.*, d.cache_delta_micro_usd
                FROM usage_events AS e
                LEFT JOIN {delta_relation} AS d USING (request_id)
                WHERE request_id = ?
                """,
                (request_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_event(row)

    def record_usage(
        self,
        *,
        request_id: str,
        provider: str,
        model: str,
        usage: TokenUsage,
        pricing: UsagePricing | None,
        occurred_at: float | None = None,
        team: str = "",
        tool: str = "",
        project: str = "",
        conversation_id: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> UsageEvent:
        event, _inserted = self.record_usage_with_status(
            request_id=request_id,
            provider=provider,
            model=model,
            usage=usage,
            pricing=pricing,
            occurred_at=occurred_at,
            team=team,
            tool=tool,
            project=project,
            conversation_id=conversation_id,
            metadata=metadata,
        )
        return event

    def record_usage_with_status(
        self,
        *,
        request_id: str,
        provider: str,
        model: str,
        usage: TokenUsage,
        pricing: UsagePricing | None,
        occurred_at: float | None = None,
        team: str = "",
        tool: str = "",
        project: str = "",
        conversation_id: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[UsageEvent, bool]:
        """Record normalized usage and report whether this call inserted it."""
        if pricing is None:
            cost = 0
            delta = None
            pricing_source = f"unpriced:{provider.lower()}:{model}"
        else:
            cost, delta = _price_usage_with_cache_delta(usage, pricing)
            pricing_source = pricing.source
        event = UsageEvent(
            request_id=request_id,
            provider=provider,
            model=model,
            usage=usage,
            cost_micro_usd=cost,
            cache_savings_micro_usd=max(0, delta) if delta is not None else 0,
            occurred_at=time.time() if occurred_at is None else occurred_at,
            team=team,
            tool=tool,
            project=project,
            conversation_id=conversation_id,
            pricing_source=pricing_source,
            metadata=dict(metadata or {}),
            cache_delta_micro_usd=delta,
        )
        inserted = self.record(event)
        if inserted:
            return event, True
        existing = self.get(request_id)
        if existing is None:
            raise RuntimeError("idempotent usage record is unavailable")
        return existing, False

    def record_provider_payload(
        self,
        *,
        request_id: str,
        provider: str,
        model: str,
        payload: Mapping[str, Any],
        pricing: UsagePricing,
        occurred_at: float | None = None,
        team: str = "",
        tool: str = "",
        project: str = "",
        conversation_id: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> UsageEvent:
        usage = parse_provider_usage(provider, payload)
        return self.record_usage(
            request_id=request_id,
            provider=provider,
            model=model,
            usage=usage,
            pricing=pricing,
            occurred_at=occurred_at,
            team=team,
            tool=tool,
            project=project,
            conversation_id=conversation_id,
            metadata=metadata,
        )

    def summary(
        self,
        *,
        since: float | None = None,
        until: float | None = None,
        **filters: str,
    ) -> dict[str, int | float | None]:
        """Summarize usage and available catalog-priced cache deltas."""
        unknown = set(filters) - self._FILTER_COLUMNS
        if unknown:
            raise ValueError(f"unsupported filters: {sorted(unknown)}")

        clauses: list[str] = []
        values: list[object] = []
        if since is not None:
            clauses.append("occurred_at >= ?")
            values.append(float(since))
        if until is not None:
            clauses.append("occurred_at <= ?")
            values.append(float(until))
        for column, value in sorted(filters.items()):
            clauses.append(f"{column} = ?")
            values.append(value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._read_cache_deltas() as delta_relation:
            row = self._conn.execute(
                f"""
                SELECT
                    COUNT(*) AS requests,
                    COALESCE(SUM(uncached_input_tokens), 0) AS uncached_input_tokens,
                    COALESCE(SUM(cache_read_tokens), 0) AS cache_read_tokens,
                    COALESCE(SUM(cache_write_tokens), 0) AS cache_write_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(cost_micro_usd), 0) AS cost_micro_usd,
                    COALESCE(SUM(cache_savings_micro_usd), 0)
                        AS cache_savings_micro_usd,
                    SUM(d.cache_delta_micro_usd) AS cache_delta_micro_usd,
                    COUNT(d.cache_delta_micro_usd) AS cache_delta_priced_requests,
                    COALESCE(SUM(
                        CASE WHEN d.cache_delta_micro_usd IS NULL
                             AND pricing_source NOT LIKE 'unpriced:%'
                        THEN 1 ELSE 0 END
                    ), 0) AS cache_delta_legacy_priced_requests,
                    COALESCE(SUM(
                        CASE WHEN pricing_source LIKE 'unpriced:%'
                        THEN 1 ELSE 0 END
                    ), 0) AS unpriced_requests
                FROM usage_events AS e
                LEFT JOIN {delta_relation} AS d USING (request_id)
                {where}
                """,
                values,
            ).fetchone()

        result: dict[str, int | float | None] = {
            key: int(row[key]) if row[key] is not None else None
            for key in row.keys()
        }
        cached = int(row["cache_read_tokens"])
        uncached = int(row["uncached_input_tokens"])
        written = int(row["cache_write_tokens"])
        result["cache_hit_token_ratio"] = cached / max(1, cached + uncached + written)
        return result

    def query(
        self,
        *,
        since: float | None = None,
        until: float | None = None,
        limit: int = 100,
        offset: int = 0,
        **filters: str,
    ) -> list[UsageEvent]:
        unknown = set(filters) - self._FILTER_COLUMNS
        if unknown:
            raise ValueError(f"unsupported filters: {sorted(unknown)}")

        clauses: list[str] = []
        values: list[object] = []
        if since is not None:
            clauses.append("occurred_at >= ?")
            values.append(float(since))
        if until is not None:
            clauses.append("occurred_at <= ?")
            values.append(float(until))
        for column, value in sorted(filters.items()):
            clauses.append(f"{column} = ?")
            values.append(value)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        values.extend([max(1, min(limit, 10_000)), max(0, offset)])

        with self._read_cache_deltas() as delta_relation:
            rows = self._conn.execute(
                f"""
                SELECT e.*, d.cache_delta_micro_usd
                FROM usage_events AS e
                LEFT JOIN {delta_relation} AS d USING (request_id)
                {where}
                ORDER BY occurred_at DESC
                LIMIT ? OFFSET ?
                """,
                values,
            ).fetchall()

        return [self._row_to_event(row) for row in rows]

    def count(
        self,
        *,
        since: float | None = None,
        until: float | None = None,
        **filters: str,
    ) -> int:
        unknown = set(filters) - self._FILTER_COLUMNS
        if unknown:
            raise ValueError(f"unsupported filters: {sorted(unknown)}")

        clauses: list[str] = []
        values: list[object] = []
        if since is not None:
            clauses.append("occurred_at >= ?")
            values.append(float(since))
        if until is not None:
            clauses.append("occurred_at <= ?")
            values.append(float(until))
        for column, value in sorted(filters.items()):
            clauses.append(f"{column} = ?")
            values.append(value)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            row = self._conn.execute(
                f"SELECT COUNT(*) FROM usage_events {where}", values
            ).fetchone()
        return int(row[0])

    def export_csv(
        self,
        *,
        since: float | None = None,
        until: float | None = None,
        **filters: str,
    ) -> str:
        """Export every matching record from one SQLite read snapshot.

        Interactive query limits must not silently truncate billing exports.
        Iterate the cursor rather than materializing UsageEvent objects (and
        their metadata) for the entire ledger before writing CSV.
        """
        unknown = set(filters) - self._FILTER_COLUMNS
        if unknown:
            raise ValueError(f"unsupported filters: {sorted(unknown)}")
        clauses: list[str] = []
        values: list[object] = []
        if since is not None:
            clauses.append("occurred_at >= ?")
            values.append(float(since))
        if until is not None:
            clauses.append("occurred_at <= ?")
            values.append(float(until))
        for column, value in sorted(filters.items()):
            clauses.append(f"{column} = ?")
            values.append(value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        buf = io.StringIO()
        writer = csv.writer(buf)
        columns = [
            "request_id", "occurred_at", "provider", "model",
            "team", "tool", "project", "conversation_id",
            "uncached_input_tokens", "cache_read_tokens",
            "cache_write_tokens", "output_tokens",
            "cost_micro_usd", "cache_savings_micro_usd",
            "pricing_source",
        ]
        writer.writerow(columns)
        # A single SELECT keeps external writers from shifting page boundaries.
        # The lock prevents this connection from being mutated mid-export.
        with self._lock:
            cursor = self._conn.execute(
                f"SELECT {', '.join(columns)} FROM usage_events {where} "
                "ORDER BY occurred_at DESC, request_id DESC",
                values,
            )
            try:
                writer.writerows(cursor)
            finally:
                cursor.close()
        return buf.getvalue()

    def _row_to_event(self, row: sqlite3.Row) -> UsageEvent:
        return UsageEvent(
            request_id=row["request_id"],
            provider=row["provider"],
            model=row["model"],
            usage=TokenUsage(
                uncached_input_tokens=row["uncached_input_tokens"],
                cache_read_tokens=row["cache_read_tokens"],
                cache_write_tokens=row["cache_write_tokens"],
                output_tokens=row["output_tokens"],
            ),
            cost_micro_usd=row["cost_micro_usd"],
            cache_savings_micro_usd=row["cache_savings_micro_usd"],
            occurred_at=row["occurred_at"],
            team=row["team"],
            tool=row["tool"],
            project=row["project"],
            conversation_id=row["conversation_id"],
            pricing_source=row["pricing_source"],
            metadata=json.loads(row["metadata_json"]),
            cache_delta_micro_usd=row["cache_delta_micro_usd"],
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "UsageLedger":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "TokenUsage",
    "UsageEvent",
    "UsageLedger",
    "UsagePricing",
    "UsagePricingCatalog",
    "parse_provider_usage",
    "parse_stream_usage",
    "price_usage",
]
