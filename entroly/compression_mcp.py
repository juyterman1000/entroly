"""MCP tools for scoped Entroly compression retrieval."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

# These always-installed boundaries patch modules only after their public classes
# are fully defined. The unified daemon remains loopback-only, while the local
# dashboard gains capability-protected writes and bounded request handling.
from . import daemon_network_security as _daemon_network_security  # noqa: F401
from . import dashboard_security as _dashboard_security  # noqa: F401
from . import dashboard_response_integrity as _dashboard_response_integrity  # noqa: F401
from .compression_retrieval_store_secure import CompressionRetrievalStore
from .optimization_ledger import OptimizationLedger

_MAX_PATH_CHARS = 4096


def _default_store_path() -> Path:
    configured = os.environ.get("ENTROLY_COMPRESSION_STORE")
    if configured:
        return Path(configured).expanduser()
    return Path(os.environ.get("ENTROLY_DIR", ".entroly")).expanduser() / "compression-store.json"


def _session_rescue_store_path() -> Path:
    """Where ``entroly proxy`` keeps the spans behind its recovery markers.

    Same defaults as the proxy: ``ENTROLY_SESSION_RESCUE_STORE``, else
    ``$ENTROLY_DIR/session_rescue_recovery.json``, else under ``~/.entroly``.
    """
    configured = os.environ.get("ENTROLY_SESSION_RESCUE_STORE")
    if configured:
        return Path(configured).expanduser()
    root = Path(os.environ.get("ENTROLY_DIR", str(Path.home() / ".entroly")))
    return root.expanduser() / "session_rescue_recovery.json"


def _default_ledger_path() -> Path:
    configured = os.environ.get("ENTROLY_OPTIMIZATION_LEDGER")
    if configured:
        return Path(configured).expanduser()
    return Path(os.environ.get("ENTROLY_DIR", ".entroly")).expanduser() / "optimization-ledger.sqlite3"


def _resolved_nonexistent_path(path: Path) -> Path:
    """Resolve existing symlinks while allowing bounded descendants to be created."""
    raw = str(path)
    if not raw or len(raw) > _MAX_PATH_CHARS or "\x00" in raw:
        raise ValueError("store path is not a safe bounded path")
    candidate = Path(os.path.abspath(os.fspath(path.expanduser())))
    ancestor = candidate
    suffix: list[str] = []
    while not ancestor.exists():
        if ancestor == ancestor.parent:
            raise ValueError("store path has no accessible existing ancestor")
        if ancestor.name in {"", ".", ".."}:
            raise ValueError("store path contains an unsafe component")
        suffix.append(ancestor.name)
        ancestor = ancestor.parent
    resolved = ancestor.resolve(strict=True)
    for component in reversed(suffix):
        resolved /= component
    return resolved


def _safe_store_path(path_override: str, configured_path: str | None) -> Path:
    selected = Path(configured_path).expanduser() if configured_path else _default_store_path()
    try:
        selected = _resolved_nonexistent_path(selected)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"configured compression store is unavailable: {exc}") from exc

    if not path_override:
        return selected
    if os.environ.get("ENTROLY_ALLOW_STORE_PATH_OVERRIDE") != "1":
        raise ValueError(
            "store_path_override is disabled; set ENTROLY_ALLOW_STORE_PATH_OVERRIDE=1 "
            "only for a trusted operator-controlled MCP client"
        )

    try:
        allowed_root = Path(
            os.environ.get("ENTROLY_STORE_OVERRIDE_ROOT", str(selected.parent))
        ).expanduser().resolve(strict=True)
        if not allowed_root.is_dir():
            raise ValueError("override root is not a directory")

        override = Path(path_override).expanduser()
        raw_override = str(override)
        if (
            not raw_override
            or len(raw_override) > _MAX_PATH_CHARS
            or "\x00" in raw_override
            or override.name in {"", ".", ".."}
        ):
            raise ValueError("override path is not safe")
        resolved_parent = override.parent.resolve(strict=True)
        if not resolved_parent.is_dir():
            raise ValueError("override parent is not a directory")
        resolved_parent.relative_to(allowed_root)
        resolved = resolved_parent / override.name
        # Resolving the parent leaves the final component symbolic. A link
        # planted at that name -- live or dangling, since a dangling link is not
        # reported by exists() -- puts the store wherever it points the moment it
        # is opened. Containment has to be decided on the path that is used.
        if resolved.is_symlink():
            target = resolved.resolve(strict=False)
            target.relative_to(allowed_root)
            resolved = target
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("store_path_override escapes the configured recovery root") from exc
    return resolved


# Store, lock, and ledger failures render the offending absolute path into their
# message. That message is model-facing, and where this recovery store lives on
# the operator's disk is not part of the retrieval answer.
_ABSOLUTE_PATH_RE = re.compile(
    r"""(?:[A-Za-z]:[\\/]|\\\\[^\s'"]|/[^\s'"/]+/)[^\s'"]*"""
)


def _redacted_error(error: Exception) -> str:
    return _ABSOLUTE_PATH_RE.sub("<path>", str(error))[:500]


def _error_payload(error: Exception, *, operation: str) -> str:
    return json.dumps(
        {
            "status": "error",
            "operation": operation,
            "error": _redacted_error(error),
        },
        indent=2,
        ensure_ascii=False,
    )


def create_compression_mcp_server(store_path: str | None = None):
    """Create a focused MCP server for scope-bound compressed-span retrieval."""
    from .mcp_sdk import load_fastmcp

    FastMCP = load_fastmcp()

    mcp = FastMCP(
        "entroly-compression",
        instructions=(
            "Retrieve omitted spans from Entroly Evidence-Locked Compression receipts. "
            "Recovery is restricted to this MCP process's store/workspace/session scope."
        ),
    )
    try:
        from . import __version__ as package_version

        mcp._mcp_server.version = package_version
    except (AttributeError, ImportError):
        pass

    def _store(path_override: str = "") -> CompressionRetrievalStore:
        path = _safe_store_path(path_override, store_path)
        return CompressionRetrievalStore(
            path,
            optimization_ledger=OptimizationLedger(_default_ledger_path()),
            require_scope=True,
        )

    @mcp.tool()
    def retrieve_compressed_span(
        receipt_id: str,
        span_id: str,
        store_path_override: str = "",
        retrieval_id: str = "",
    ) -> str:
        """Retrieve one in-scope span and debit returned tokens from savings."""
        try:
            store = _store(store_path_override)
            span = store.retrieve_span(
                receipt_id,
                span_id,
                retrieval_id=retrieval_id or None,
            )
            # A marker the agent saw came from ``entroly proxy``, which writes to
            # its own session rescue store. With no store chosen explicitly, look
            # there too; scope checks still apply, so another workspace's spans
            # stay unreadable.
            if (
                span is None
                and not store_path_override
                and not store_path
                and not os.environ.get("ENTROLY_COMPRESSION_STORE")
            ):
                rescue_path = _session_rescue_store_path()
                if rescue_path.is_file():
                    span = CompressionRetrievalStore(
                        _resolved_nonexistent_path(rescue_path),
                        optimization_ledger=OptimizationLedger(_default_ledger_path()),
                        require_scope=True,
                    ).retrieve_span(
                        receipt_id,
                        span_id,
                        retrieval_id=retrieval_id or None,
                    )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            return _error_payload(exc, operation="retrieve_compressed_span")
        if span is None:
            return json.dumps(
                {"status": "not_found", "receipt_id": receipt_id, "span_id": span_id},
                indent=2,
            )
        return json.dumps(
            {"status": "ok", "span": span.as_dict()},
            indent=2,
            ensure_ascii=False,
        )

    @mcp.tool()
    def search_compressed_spans(
        query: str,
        limit: int = 5,
        store_path_override: str = "",
        retrieval_id: str = "",
        max_tokens_per_span: int = 600,
    ) -> str:
        """Search in-scope spans and return bounded exact excerpts."""
        try:
            store = _store(store_path_override)
            spans = store.search_exact_excerpts(
                query,
                limit=max(1, min(int(limit), 20)),
                max_tokens_per_span=max(32, min(int(max_tokens_per_span), 8_000)),
                record_retrieval=True,
                retrieval_id=retrieval_id or None,
            )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            return _error_payload(exc, operation="search_compressed_spans")
        return json.dumps(
            {"status": "ok", "query": query, "spans": [span.as_dict() for span in spans]},
            indent=2,
            ensure_ascii=False,
        )

    @mcp.tool()
    def list_compression_receipts(store_path_override: str = "") -> str:
        """List only receipts visible to this workspace/session scope."""
        try:
            store = _store(store_path_override)
            receipts = store.list_receipts()
            savings = store.savings_summary()
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            return _error_payload(exc, operation="list_compression_receipts")
        return json.dumps(
            {
                "status": "ok",
                "receipts": receipts,
                "savings": savings,
            },
            indent=2,
            ensure_ascii=False,
        )

    return mcp


def main() -> None:
    create_compression_mcp_server().run()


if __name__ == "__main__":
    main()


__all__ = ["create_compression_mcp_server"]
