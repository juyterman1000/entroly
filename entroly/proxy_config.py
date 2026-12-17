"""
Entroly Proxy Configuration
============================

Configuration for the prompt compiler proxy.
All settings have sensible defaults and can be overridden via environment variables.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .models.registry import ModelResolution, get_model_registry, resolve_model


@dataclass(frozen=True)
class ProviderCapability:
    """Provider metadata used by routing, header forwarding, and budgets."""

    name: str
    base_url_attr: str
    env_var: str
    auth_headers: tuple[str, ...]
    header_prefixes: tuple[str, ...]
    context_windows: dict[str, int]
    streaming_path_markers: tuple[str, ...] = ()
    supports_tools: bool = True
    supports_vision: bool = True


logger = logging.getLogger("entroly.proxy")

# ── operator-selected header forwarding ───────────────────────────────────
#
# The proxy forwards a provider's own header families and drops every other
# client header, so an unknown header never reaches a provider by accident.
# That default also strips the tags a gateway *behind* Entroly keys on: a run
# or team id for usage attribution, a trace id for an observability layer.
# ENTROLY_FORWARD_HEADERS names the ones to keep. It is opt-in and can only
# add ordinary metadata headers: credentials, cookies, transport headers and
# Entroly's own control headers are refused whatever the list says.

_FORWARD_HEADER_TOKEN = frozenset("abcdefghijklmnopqrstuvwxyz0123456789-_.")
_FORWARD_MIN_PREFIX = 3
_NEVER_FORWARD_HEADERS = frozenset(
    {
        # credentials: forwarded only by the provider's own auth rule
        "authorization", "proxy-authorization", "x-api-key", "api-key",
        "x-goog-api-key", "cookie", "set-cookie",
        # transport: owned by the HTTP client for the upstream connection
        "host", "content-length", "content-type", "content-encoding",
        "transfer-encoding", "connection", "keep-alive", "te", "trailer",
        "upgrade", "proxy-authenticate", "accept-encoding", "expect",
    }
)
_NEVER_FORWARD_PREFIXES = ("x-entroly-", "proxy-", "sec-")


@dataclass(frozen=True)
class ForwardHeaderRules:
    """Parsed ENTROLY_FORWARD_HEADERS: what to keep, and what was refused."""

    names: frozenset[str] = frozenset()
    prefixes: tuple[str, ...] = ()
    rejected: tuple[str, ...] = ()

    def allows(self, lower_name: str) -> bool:
        if not (self.names or self.prefixes):
            return False
        if _never_forward(lower_name):
            return False
        return lower_name in self.names or lower_name.startswith(self.prefixes)

    def describe(self) -> list[str]:
        return sorted(self.names) + [f"{prefix}*" for prefix in self.prefixes]


def _never_forward(lower_name: str) -> bool:
    return lower_name in _NEVER_FORWARD_HEADERS or lower_name.startswith(
        _NEVER_FORWARD_PREFIXES
    )


@lru_cache(maxsize=32)
def forward_header_rules(spec: str) -> ForwardHeaderRules:
    """Parse a comma-separated list of header names and ``prefix-*`` entries.

    An entry that could carry a credential or change the transport, a bare
    ``*``, or a prefix shorter than three characters is refused and reported,
    never widened or guessed at. Parsed once per distinct value.
    """
    names: set[str] = set()
    prefixes: list[str] = []
    rejected: list[str] = []
    for raw in (spec or "").split(","):
        entry = raw.strip().lower()
        if not entry:
            continue
        is_prefix = entry.endswith("*")
        stem = entry[:-1] if is_prefix else entry
        valid = bool(stem) and all(ch in _FORWARD_HEADER_TOKEN for ch in stem)
        if is_prefix:
            # A prefix must not be able to match a refused header either.
            valid = (
                valid
                and len(stem) >= _FORWARD_MIN_PREFIX
                and not any(
                    blocked.startswith(stem) for blocked in _NEVER_FORWARD_HEADERS
                )
                and not any(
                    blocked.startswith(stem) or stem.startswith(blocked)
                    for blocked in _NEVER_FORWARD_PREFIXES
                )
            )
        else:
            valid = valid and not _never_forward(stem)
        if not valid:
            rejected.append(entry)
        elif is_prefix:
            if stem not in prefixes:
                prefixes.append(stem)
        else:
            names.add(stem)
    rules = ForwardHeaderRules(frozenset(names), tuple(prefixes), tuple(rejected))
    if rules.rejected:
        logger.warning(
            "ENTROLY_FORWARD_HEADERS: ignored %s (credentials, cookies, transport "
            "and x-entroly-* headers cannot be forwarded; a prefix needs at least "
            "%d characters)",
            ", ".join(rules.rejected),
            _FORWARD_MIN_PREFIX,
        )
    if rules.names or rules.prefixes:
        logger.info(
            "Forwarding extra client headers upstream: %s", ", ".join(rules.describe())
        )
    return rules


PROVIDER_CAPABILITIES: dict[str, ProviderCapability] = {
    "openai": ProviderCapability(
        name="openai",
        base_url_attr="openai_base_url",
        env_var="ENTROLY_OPENAI_BASE",
        auth_headers=("authorization", "api-key", "x-api-key"),
        header_prefixes=(
            "openai-",
            "x-openai-",
            "x-stainless-",
            "x-client-",
            "x-request-",
            "x-ms-",
            "azure-",
        ),
        context_windows={
            "gpt-4o": 128_000,
            "gpt-4o-mini": 128_000,
            "gpt-4-turbo": 128_000,
            "gpt-4": 8_192,
            "gpt-3.5-turbo": 16_385,
            "o1": 200_000,
            "o1-mini": 128_000,
            "o1-pro": 200_000,
            "o3": 200_000,
            "o3-mini": 200_000,
            "o4-mini": 200_000,
            "deepseek-": 128_000,
            "qwen-": 128_000,
            "mistral-": 128_000,
        },
    ),
    "anthropic": ProviderCapability(
        name="anthropic",
        base_url_attr="anthropic_base_url",
        env_var="ENTROLY_ANTHROPIC_BASE",
        auth_headers=("x-api-key", "authorization"),
        header_prefixes=(
            "anthropic-",
            "x-stainless-",
            "x-client-",
            "x-request-",
        ),
        context_windows={
            "claude-opus-4-6": 200_000,
            "claude-opus-4-20250514": 200_000,
            "claude-sonnet-4-5-20250929": 200_000,
            "claude-sonnet-4-20250514": 200_000,
            "claude-haiku-4-5-20251001": 200_000,
            "claude-3-5-sonnet-20241022": 200_000,
            "claude-3-5-haiku-20241022": 200_000,
            "claude-3-haiku-20240307": 200_000,
        },
    ),
    "gemini": ProviderCapability(
        name="gemini",
        base_url_attr="gemini_base_url",
        env_var="ENTROLY_GEMINI_BASE",
        auth_headers=("x-goog-api-key", "authorization"),
        header_prefixes=(
            "x-goog-",
            "x-goog-api-",
            "x-client-",
            "x-request-",
        ),
        streaming_path_markers=("streamGenerateContent",),
        context_windows={
            "gemini-2.5-pro": 1_048_576,
            "gemini-2.5-flash": 1_048_576,
            "gemini-2.0-flash": 1_048_576,
            "gemini-2.0-flash-lite": 1_048_576,
            "gemini-1.5-pro": 2_097_152,
            "gemini-1.5-flash": 1_048_576,
        },
    ),
}


def provider_capability(provider: str) -> ProviderCapability:
    """Return provider metadata, defaulting unknown routes to OpenAI-compatible."""
    return PROVIDER_CAPABILITIES.get(provider, PROVIDER_CAPABILITIES["openai"])


# Compatibility view for callers that inspect the old flat map. The live budget
# path below resolves through the provenance-aware registry instead.
MODEL_CONTEXT_WINDOWS: dict[str, int] = {}
for _provider in PROVIDER_CAPABILITIES.values():
    MODEL_CONTEXT_WINDOWS.update(_provider.context_windows)
for _model in get_model_registry().all():
    if _model.context_window is None:
        continue
    for _alias in (_model.id, *_model.aliases):
        MODEL_CONTEXT_WINDOWS[_alias] = _model.context_window

_DEFAULT_CONTEXT_WINDOW = int(os.environ.get("ENTROLY_UNKNOWN_MODEL_CONTEXT", "128000"))


@lru_cache(maxsize=512)
def _warn_model_resolution_once(model_id: str, warning: str) -> None:
    logging.getLogger("entroly.proxy").warning(
        "Model intelligence warning for %s: %s", model_id, warning
    )


def model_resolution_for_model(model: str) -> ModelResolution:
    """Resolve model metadata with provenance and a visible fallback warning."""
    resolution = resolve_model(model)
    if resolution.warning:
        _warn_model_resolution_once(resolution.model_id, resolution.warning)
    return resolution


def context_window_for_model(model: str) -> int:
    """Return the authoritative context window for a model or safe fallback."""
    return model_resolution_for_model(model).context_window


def model_input_budget_for_model(
    model: str,
    *,
    requested_output_tokens: int | None = None,
    safety_fraction: float = 0.05,
) -> int:
    """Return a safe input ceiling after output and uncertainty reservation."""
    return model_resolution_for_model(model).effective_input_budget(
        requested_output_tokens=requested_output_tokens,
        safety_fraction=safety_fraction,
    )


# ══════════════════════════════════════════════════════════════════════
# Single-Dial Quality Profiles
# ══════════════════════════════════════════════════════════════════════
#
# Single-knob control: one `quality` parameter [0, 1] that auto-derives
# all tuning parameters via Pareto-front interpolation.
#
# quality=0.0 → "speed":   minimal budget, aggressive pruning, fast
# quality=0.5 → "balanced": current defaults
# quality=1.0 → "quality":  generous budget, full diversity, thorough
#
# For each numeric param p:
#   p(q) = p_speed × (1 - q) + p_quality × q
#
# Boolean features are enabled above a threshold:
#   feature(q) = q >= threshold
#
# Profiles are defined as dicts for easy extension and autotune overlay.
# ══════════════════════════════════════════════════════════════════════

_PROFILE_SPEED = {
    "context_fraction": 0.08,
    "ecdb_min_budget": 200,
    "ecdb_max_fraction": 0.15,
    "ecdb_sigmoid_steepness": 4.0,    # aggressive budget scaling
    "ecdb_sigmoid_base": 0.3,
    "ecdb_sigmoid_range": 1.0,
    "ecdb_codebase_divisor": 400.0,   # less codebase scaling
    "ecdb_codebase_cap": 1.5,
    "ios_skeleton_info_factor": 0.50,  # skeletons carry less info (aggressive)
    "ios_reference_info_factor": 0.10,
    "ios_diversity_floor": 0.05,
    "fisher_scale": 0.45,
    "trajectory_c_min": 0.5,          # faster convergence
    "trajectory_lambda": 0.10,
    "egtc_alpha": 1.2,
    "egtc_gamma": 1.5,
    "egtc_epsilon": 0.6,
    # Thresholds for features (enabled when quality >= threshold)
    "_thresh_multi_resolution": 0.3,
    "_thresh_diversity": 0.2,
    "_thresh_hierarchical": 0.4,
    "_thresh_ltm": 0.3,
    "_thresh_trajectory": 0.3,
}

_PROFILE_QUALITY = {
    "context_fraction": 0.25,
    "ecdb_min_budget": 800,
    "ecdb_max_fraction": 0.45,
    "ecdb_sigmoid_steepness": 2.0,    # gentler budget scaling
    "ecdb_sigmoid_base": 0.6,
    "ecdb_sigmoid_range": 2.0,
    "ecdb_codebase_divisor": 100.0,   # more codebase scaling
    "ecdb_codebase_cap": 3.0,
    "ios_skeleton_info_factor": 0.80,  # skeletons carry more info
    "ios_reference_info_factor": 0.25,
    "ios_diversity_floor": 0.15,
    "fisher_scale": 0.65,
    "trajectory_c_min": 0.7,          # gentler convergence
    "trajectory_lambda": 0.05,
    "egtc_alpha": 2.0,
    "egtc_gamma": 1.0,
    "egtc_epsilon": 0.4,
    "_thresh_multi_resolution": 0.3,
    "_thresh_diversity": 0.2,
    "_thresh_hierarchical": 0.4,
    "_thresh_ltm": 0.3,
    "_thresh_trajectory": 0.3,
}


# Named quality presets for human-friendly --quality flag
QUALITY_PRESETS = {
    "speed": 0.0,
    "fast": 0.25,
    "balanced": 0.5,
    "quality": 0.8,
    "max": 1.0,
}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        logging.getLogger("entroly.proxy").warning(
            "Invalid %s=%r; using default %s", name, raw, default
        )
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        logging.getLogger("entroly.proxy").warning(
            "Invalid %s=%r; using default %s", name, raw, default
        )
        return default


def _env_optional_float(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        logging.getLogger("entroly.proxy").warning(
            "Invalid %s=%r; ignoring override", name, raw
        )
        return None


CONTEXT_INJECTION_MODES = ("off", "chat", "always")


def resolve_context_injection(value: str | None) -> str:
    """Normalise ENTROLY_CONTEXT_INJECTION; anything unrecognised is ``off``.

    Unknown values fall back to the mode that adds nothing, so a typo can
    never turn on a feature that enlarges requests.
    """
    mode = str(value or "").strip().lower()
    if mode in {"1", "true", "yes", "on"}:
        return "always"
    if mode in CONTEXT_INJECTION_MODES:
        return mode
    if mode not in {"", "0", "false", "no"}:
        logging.getLogger("entroly.proxy").warning(
            "Invalid ENTROLY_CONTEXT_INJECTION=%r; using 'off'", value
        )
    return "off"


def resolve_quality(value: str) -> float:
    """Accept either a named preset or a float 0.0-1.0."""
    if value in QUALITY_PRESETS:
        return QUALITY_PRESETS[value]
    try:
        q = float(value)
        if 0.0 <= q <= 1.0:
            return q
        raise ValueError(f"quality must be 0.0-1.0, got {q}")
    except ValueError as e:
        if "could not convert" in str(e) or "quality must be" in str(e):
            valid = ", ".join(QUALITY_PRESETS.keys())
            raise ValueError(
                f"Unknown quality preset '{value}'. Valid: {valid} or 0.0-1.0"
            ) from None
        raise


def _interpolate_profiles(quality: float) -> dict:
    """Linearly interpolate between speed and quality profiles."""
    q = max(0.0, min(1.0, quality))
    result = {}
    for key in _PROFILE_SPEED:
        if key.startswith("_"):
            continue
        s = _PROFILE_SPEED[key]
        qv = _PROFILE_QUALITY[key]
        if isinstance(s, int) and isinstance(qv, int):
            result[key] = int(s * (1 - q) + qv * q)
        else:
            result[key] = round(float(s) * (1 - q) + float(qv) * q, 6)
    return result


@dataclass
class ProxyConfig:
    """Configuration for the entroly prompt compiler proxy.

    Supports two configuration modes:
      1. Explicit: set each parameter individually via env vars
      2. Single-dial: set ENTROLY_QUALITY=[0,1] to auto-derive all params
    """

    port: int = 9377
    host: str = "127.0.0.1"

    openai_base_url: str = "https://api.openai.com"
    anthropic_base_url: str = "https://api.anthropic.com"
    gemini_base_url: str = "https://generativelanguage.googleapis.com"

    # Single-dial quality knob: None = use explicit params, 0-1 = auto-derive
    quality: float | None = None

    # Fraction of model context window to use for injected context (0.0-1.0)
    context_fraction: float = 0.15

    # When the proxy adds repository context to a request.
    #   off     the request is forwarded with nothing added (default)
    #   chat    only requests that declare no tools
    #   always  every request with a new user question
    # Injection can only make a request larger: the client never sent the
    # text, so nothing is removed to pay for it. Measured on this repository
    # through the proxy, a selection adds up to the whole injection budget
    # (~30,000 tokens at the default fraction) and 4-6 s of ranking to each
    # new question. That is worth paying when the model has no other way to
    # see the code, and is pure cost for an agent that reads files itself or
    # an application whose prompts are not about this repository. The proxy
    # cannot tell those apart from the request, so the operator says which.
    context_injection: str = "off"
    responses_instructions_cache_workaround: bool = False
    provider_usage_otel: bool = False

    enable_query_refinement: bool = True
    enable_ltm: bool = True
    enable_security_scan: bool = True
    enable_trajectory_convergence: bool = True
    enable_prompt_directives: bool = True
    enable_hierarchical_compression: bool = True
    enable_conversation_compression: bool = True
    enable_passive_feedback: bool = True
    # Explicit opt-in: embedded images are otherwise byte-for-byte preserved.
    enable_image_optimization: bool = False
    image_optimization_max_images: int = 8
    image_optimization_max_bytes: int = 20 * 1024 * 1024

    # Pipeline hardening
    enable_aged_tool_pruning: bool = True
    aged_tool_tail_window: int = 4
    tool_result_policy: str = "auto"
    tool_result_excluded_tools: str = ""
    # File reads and program source are forwarded as the client sent them:
    # the line codec drops the lines between its anchors, and in source those
    # lines are the function body. Off restores the earlier behaviour, where
    # every tool result over the block budget is cut.
    protect_file_reads: bool = True
    # A tool result byte-identical to an earlier one in the same request is
    # replaced by one line pointing at the earlier copy.
    dedupe_tool_results: bool = True
    # Extra client request headers to pass to the provider endpoint, by exact
    # name or `prefix-*` (ENTROLY_FORWARD_HEADERS). Empty: only the provider's
    # own header families are forwarded, as before.
    forward_headers: str = ""
    enable_context_sanitizer: bool = True
    enable_ecp_anti_thrash: bool = True

    # WITNESS: proof-carrying factuality gateway on model outputs.
    # off/audit/annotate/strict. Audit adds certificates/headers only;
    # annotate appends warnings; strict suppresses unsupported factual claims.
    # Empty (unset) means audit unless ENTROLY_WITNESS=0; an explicit "off"
    # is honoured.
    witness_mode: str = ""
    witness_use_nli: bool = False
    witness_embed: bool = False
    witness_profile: str = "auto"

    # EICV: Evidence-Invariant Causal Verification (auto-suppression).
    # Runs AFTER WITNESS as the final hallucination guard. Fully deterministic
    # local computation — no neural model, no LLM calls. Configurable
    # independent of WITNESS. See benchmarks/results/ for accuracy numbers
    # on the public test sets evaluated (FEVER, SQuAD v2, HaluEval-QA).
    #   off       → disabled
    #   audit     → analyze every response; emit X-Entroly-EICV-* headers only (DEFAULT)
    #   annotate  → keep body, append "[Entroly EICV] verification warnings"
    #   strict    → graduated 4-action rewrite of hallucinated claims
    # profile: rag | qa | summarization | dialogue | fact_check | default
    # Note: false-positive and false-negative rates are non-zero; see
    # benchmarks/results/fever_esg.json for our measured operating points.
    eicv_mode: str = "audit"
    eicv_profile: str = "rag"
    eicv_embed: bool = False

    # Context window size (auto-detected per model, this is the fallback)
    context_window: int = 128_000

    # IOS: Information-Optimal Selection
    enable_ios: bool = True
    enable_ios_diversity: bool = True
    enable_ios_multi_resolution: bool = True

    # ECDB: Entropy-Calibrated Dynamic Budget
    enable_dynamic_budget: bool = True
    ecdb_min_budget: int = 500
    ecdb_max_fraction: float = 0.30
    ecdb_sigmoid_steepness: float = 3.0
    ecdb_sigmoid_base: float = 0.5
    ecdb_sigmoid_range: float = 1.5
    ecdb_codebase_divisor: float = 200.0
    ecdb_codebase_cap: float = 2.0

    # ACB: Adaptive Compression Budget — per-query learned budget predictor.
    # When True and the ACB model is trained (≥20 examples), budget is predicted
    # per-query. Before that, falls through to ECDB / static.
    enable_adaptive_budget: bool = True

    # CSE: Context Scaffolding Engine — structural dependency preamble.
    # Generates a ~200-token dependency map showing how selected files relate.
    # Builds on code-graph rendering and structured reasoning streams.
    # Enables small models (Haiku) to match large model (Opus) performance
    # by pre-connecting cross-file relationships. Always net token-negative:
    # +200 tokens for scaffold, −2000+ tokens from dropping "just in case" files.
    enable_context_scaffold: bool = True
    scaffold_max_tokens: int = 300

    # IOS: tunable info factors and diversity floor
    ios_skeleton_info_factor: float = 0.70
    ios_reference_info_factor: float = 0.15
    ios_diversity_floor: float = 0.10

    # EGTC v2 coefficients (overridable by autotune daemon via tuning_config.json)
    fisher_scale: float = 0.55
    egtc_alpha: float = 1.6       # vagueness coefficient
    egtc_gamma: float = 1.2       # sufficiency coefficient
    egtc_epsilon: float = 0.5     # dispersion coefficient
    trajectory_c_min: float = 0.6
    trajectory_lambda: float = 0.07

    @classmethod
    def from_env(cls) -> ProxyConfig:
        """Create config from environment variables, with tuning_config.json overlay.

        Supports single-dial mode: set ENTROLY_QUALITY=0.0–1.0 to auto-derive
        all numeric params from Pareto-interpolated profiles.
        """
        quality = _env_optional_float("ENTROLY_QUALITY")

        config = cls(
            port=_env_int("ENTROLY_PROXY_PORT", 9377),
            host=os.environ.get("ENTROLY_PROXY_HOST", "127.0.0.1"),
            quality=quality,
            openai_base_url=os.environ.get(
                "ENTROLY_OPENAI_BASE", "https://api.openai.com"
            ),
            anthropic_base_url=os.environ.get(
                "ENTROLY_ANTHROPIC_BASE", "https://api.anthropic.com"
            ),
            gemini_base_url=os.environ.get(
                "ENTROLY_GEMINI_BASE",
                "https://generativelanguage.googleapis.com",
            ),
            context_fraction=_env_float("ENTROLY_CONTEXT_FRACTION", 0.15),
            context_injection=resolve_context_injection(
                os.environ.get("ENTROLY_CONTEXT_INJECTION", "off")
            ),
            responses_instructions_cache_workaround=(
                os.environ.get("ENTROLY_RESPONSES_INSTRUCTIONS_CACHE_WORKAROUND", "0").lower()
                in {"1", "true", "yes", "on"}
            ),
            provider_usage_otel=(
                os.environ.get("ENTROLY_PROVIDER_USAGE_OTEL", "0").strip().lower()
                in {"1", "true", "yes", "on"}
            ),
            enable_trajectory_convergence=(
                os.environ.get("ENTROLY_TRAJECTORY_CONVERGENCE", "1") != "0"
            ),
            enable_conversation_compression=(
                os.environ.get("ENTROLY_CONVERSATION_COMPRESSION", "1") != "0"
            ),
            enable_image_optimization=(
                os.environ.get("ENTROLY_IMAGE_OPTIMIZATION", "0").lower()
                in {"1", "true", "yes", "on"}
            ),
            image_optimization_max_images=_env_int(
                "ENTROLY_IMAGE_OPTIMIZATION_MAX_IMAGES", 8
            ),
            image_optimization_max_bytes=_env_int(
                "ENTROLY_IMAGE_OPTIMIZATION_MAX_BYTES", 20 * 1024 * 1024
            ),
            tool_result_policy=os.environ.get(
                "ENTROLY_TOOL_RESULT_POLICY", "auto"
            ).strip().lower() or "auto",
            tool_result_excluded_tools=os.environ.get(
                "ENTROLY_TOOL_RESULT_EXCLUDE", ""
            ),
            protect_file_reads=(
                os.environ.get("ENTROLY_PROTECT_FILE_READS", "1").strip().lower()
                not in {"0", "false", "no", "off"}
            ),
            dedupe_tool_results=(
                os.environ.get("ENTROLY_TOOL_RESULT_DEDUP", "1").strip().lower()
                not in {"0", "false", "no", "off"}
            ),
            forward_headers=os.environ.get("ENTROLY_FORWARD_HEADERS", ""),
            witness_mode=os.environ.get("ENTROLY_WITNESS_MODE", ""),
            witness_use_nli=(
                os.environ.get("ENTROLY_WITNESS_NLI", "0") == "1"
            ),
            witness_embed=(
                os.environ.get("ENTROLY_WITNESS_EMBED", "0") == "1"
            ),
            witness_profile=os.environ.get("ENTROLY_WITNESS_PROFILE", "auto"),
            fisher_scale=_env_float("ENTROLY_FISHER_SCALE", 0.55),
            trajectory_c_min=_env_float("ENTROLY_TRAJECTORY_CMIN", 0.6),
            trajectory_lambda=_env_float("ENTROLY_TRAJECTORY_LAMBDA", 0.07),
        )

        # Single-dial mode: auto-derive params from quality knob
        if quality is not None:
            config._apply_quality_dial(quality)

        # Overlay tunable coefficients from tuning_config.json (written by autotune)
        config._load_tuned_coefficients()
        return config

    def _apply_quality_dial(self, quality: float) -> None:
        """Apply single-dial quality interpolation.

        Derives all numeric tuning parameters from the quality knob
        via linear interpolation between speed (q=0) and quality (q=1)
        profiles on the Pareto front of the speed-accuracy tradeoff.
        Boolean features are enabled when quality >= their threshold.
        """
        q = max(0.0, min(1.0, quality))
        params = _interpolate_profiles(q)

        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)

        # Boolean features: enabled above threshold
        self.enable_ios_multi_resolution = q >= _PROFILE_SPEED.get("_thresh_multi_resolution", 0.3)
        self.enable_ios_diversity = q >= _PROFILE_SPEED.get("_thresh_diversity", 0.2)
        self.enable_hierarchical_compression = q >= _PROFILE_SPEED.get("_thresh_hierarchical", 0.4)
        self.enable_ltm = q >= _PROFILE_SPEED.get("_thresh_ltm", 0.3)
        self.enable_trajectory_convergence = q >= _PROFILE_SPEED.get("_thresh_trajectory", 0.3)

        logger = logging.getLogger("entroly.proxy")
        logger.info(f"Single-dial quality={q:.2f}: context_fraction={self.context_fraction:.3f}, "
                    f"ecdb_min_budget={self.ecdb_min_budget}, diversity={self.enable_ios_diversity}")

    def _load_tuned_coefficients(self) -> None:
        """Load tunable coefficients from tuning_config.json if present.

        Overlays EGTC, IOS, and ECDB params from the autotune-managed config.
        Each param falls back to the dataclass default if absent.
        """
        from .config import load_active_tuning_config

        active_config = load_active_tuning_config()
        if active_config is None:
            return
        tc_path, tc = active_config

        if not isinstance(tc, dict):
            return  # Guard against non-object JSON (e.g. array or string)

        logger = logging.getLogger("entroly.proxy")

        # EGTC coefficients
        egtc = tc.get("egtc", {})
        if egtc:
            for key, attr in (
                ("fisher_scale", "fisher_scale"),
                ("alpha", "egtc_alpha"),
                ("gamma", "egtc_gamma"),
                ("epsilon", "egtc_epsilon"),
                ("trajectory_c_min", "trajectory_c_min"),
                ("trajectory_lambda", "trajectory_lambda"),
            ):
                if key in egtc:
                    setattr(self, attr, float(egtc[key]))
            logger.debug(f"EGTC coefficients from {tc_path}: {egtc}")

        # IOS coefficients
        ios = tc.get("ios", {})
        if ios:
            if "skeleton_info_factor" in ios:
                self.ios_skeleton_info_factor = float(ios["skeleton_info_factor"])
            if "reference_info_factor" in ios:
                self.ios_reference_info_factor = float(ios["reference_info_factor"])
            if "diversity_floor" in ios:
                self.ios_diversity_floor = float(ios["diversity_floor"])
            logger.debug(f"IOS coefficients from {tc_path}: {ios}")

        # ECDB coefficients
        ecdb = tc.get("ecdb", {})
        if ecdb:
            for key in (
                "min_budget", "max_fraction", "sigmoid_steepness",
                "sigmoid_base", "sigmoid_range",
                "codebase_divisor", "codebase_cap",
            ):
                attr = f"ecdb_{key}"
                if key in ecdb and hasattr(self, attr):
                    val = ecdb[key]
                    setattr(self, attr, int(val) if key == "min_budget" else float(val))
            logger.debug(f"ECDB coefficients from {tc_path}: {ecdb}")
