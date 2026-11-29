"""
Entroly Configuration
==========================

Central configuration for the context optimization engine.
All tunable parameters live here — no magic numbers buried in code.
"""

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path


def _project_checkpoint_dir(*, read_only: bool = False) -> Path:
    """Return a project-isolated checkpoint directory.

    Uses ENTROLY_DIR if set, otherwise hashes the cwd to create
    ~/.entroly/checkpoints/{project_hash}/ so multiple projects
    don't bleed fragments into each other. When HOME cannot be written the
    data goes to this account's private temporary directory instead (see
    ``entroly.private_temp``), never to a name another account can claim.
    """
    explicit = os.environ.get("ENTROLY_DIR")
    if explicit:
        return Path(explicit)
    cwd = os.getcwd()
    project_hash = hashlib.sha256(cwd.encode()).hexdigest()[:12]
    default_dir = Path(os.path.expanduser(f"~/.entroly/checkpoints/{project_hash}"))
    if read_only:
        from .private_temp import existing_account_temp_dir

        # Resolve to the directory the writer would have chosen, without
        # creating anything.
        #
        # Returning `default_dir` merely because it *exists* diverged from the
        # writer, which falls back to private temp whenever the write probe
        # fails -- a read-only mount, a quota, an ACL, or a non-directory at
        # that path. Autotune then recorded into the fallback while
        # `entroly learning-history` read the empty home directory and printed
        # `"records": [], "retained_records": 0` with exit 0, giving no sign it
        # had looked somewhere else.
        fallback = existing_account_temp_dir()
        fallback_dir = None if fallback is None else fallback / "checkpoints" / project_hash
        if default_dir.exists() and os.access(default_dir, os.W_OK):
            return default_dir
        # Home is unusable for writing, so prefer a fallback that already holds
        # data; otherwise name home, which is where a reader should look first.
        if fallback_dir is not None and fallback_dir.exists():
            return fallback_dir
        if default_dir.exists():
            return default_dir
        return fallback_dir if fallback_dir is not None else default_dir
    try:
        default_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        probe = default_dir / ".entroly_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return default_dir
    except OSError as exc:
        from entroly.private_temp import (
            NoPrivateDataDir,
            account_temp_dir,
            account_temp_path,
            reason,
        )

        try:
            fallback_dir = account_temp_dir() / "checkpoints" / project_hash
            fallback_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as fallback_exc:
            raise NoPrivateDataDir(
                f"Entroly has nowhere private to keep this project's data: it "
                f"cannot write {default_dir} ({reason(exc)}) and will not use "
                f"{account_temp_path()} ({reason(fallback_exc)}). Set "
                "ENTROLY_DIR to a writable directory only you can read."
            ) from fallback_exc
        # Recovery stores and other checkpoint data land here; a temporary
        # directory the system may clear must never be chosen silently.
        import warnings

        warnings.warn(
            f"Entroly cannot write {default_dir} ({reason(exc)}); using "
            f"{fallback_dir}, which only this account can open, under the "
            "system temporary directory instead. Set ENTROLY_DIR to choose "
            "where this data is kept.",
            RuntimeWarning,
            stacklevel=2,
        )
        return fallback_dir


def tuning_config_candidates() -> list[Path]:
    """Return tuning config read candidates in runtime precedence order."""
    here = Path(__file__).resolve().parent
    candidates: list[Path] = []
    explicit = os.environ.get("ENTROLY_TUNING_CONFIG")
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend(
        [
            _project_checkpoint_dir() / "tuning_config.json",
            here / "data" / "tuning_defaults.json",
            here / "tuning_config.json",
            here.parent / "tuning_config.json",
            # Historical benchmark output is kept as a last-resort development
            # fallback only. It may use legacy flat keys and should never outrank
            # the packaged runtime defaults shipped to fresh projects.
            here.parent / "bench" / "tuning_config.json",
        ]
    )
    return candidates


def load_active_tuning_config() -> tuple[Path, dict] | None:
    """Load the first valid tuning config, falling back to shipped defaults."""
    for path in tuning_config_candidates():
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            continue
        if isinstance(data, dict):
            return path, data
    return None


def writable_tuning_config_path(*, read_only: bool = False) -> Path:
    """Return the project-scoped tuning config path, optionally without probing writes."""
    return _project_checkpoint_dir(read_only=read_only) / "tuning_config.json"


@dataclass
class EntrolyConfig:
    """Configuration for the Entroly MCP server."""

    # ── Token Budget ────────────────────────────────────────────────────
    default_token_budget: int = 128_000
    """Default max tokens for context optimization (matches GPT-4 Turbo)."""

    max_fragments: int = 10_000
    """Maximum context fragments tracked per session."""

    # ── Knapsack Optimizer Weights ──────────────────────────────────────
    weight_recency: float = 0.30
    """How much to weight recency (turns since last access)."""

    weight_frequency: float = 0.25
    """How much to weight access frequency."""

    weight_semantic_sim: float = 0.25
    """How much to weight semantic similarity to current query."""

    weight_entropy: float = 0.20
    """How much to weight information density (Shannon entropy)."""

    exploration_rate: float = 0.0
    """Knapsack exploration rate — fraction of budget spent exploring
    lower-ranked fragments (epsilon-greedy). The shipped default is 0 so
    selection is reproducible; autotune or explicit config may opt into
    non-zero exploration."""

    # ── Exponential Recency Decay ───────────────────────────────────────
    decay_half_life_turns: int = 15
    """Number of turns for a fragment's relevance to halve."""

    min_relevance_threshold: float = 0.05
    """Fragments below this relevance get evicted entirely."""

    # ── Deduplication ───────────────────────────────────────────────────
    dedup_similarity_threshold: float = 0.92
    """SimHash Jaccard threshold above which fragments are considered duplicates."""

    dedup_hamming_threshold: int = 3
    """SimHash Hamming-distance threshold used by the engine's dedup index
    (max bit-difference to treat two fragments as duplicates). Tuned by
    `entroly autotune`. Distinct from the Jaccard threshold above."""

    # ── Information-Optimal Selection (IOS) ─────────────────────────────
    ios_skeleton_info_factor: float = 0.70
    """Information retained when a fragment is compressed to its skeleton
    (signatures + docstrings). Tuned by `entroly autotune`."""

    ios_reference_info_factor: float = 0.15
    """Information retained when a fragment is reduced to a reference."""

    ios_diversity_floor: float = 0.10
    """Minimum submodular-diversity weight in IOS selection."""

    ios_redundancy_gate: float = 1.0
    """Confidence-bounded similarity at which a candidate is refused outright.

    **1.0 disables this.** The mechanism is wired and tested, but no threshold
    at the fingerprint width it uses is both safe and useful, so it ships off.

    Distinct from ``ios_diversity_floor``, which only bounds how far a
    candidate's value may be *discounted*. A discount cannot exclude anything:
    IOS admits whatever fits the remaining budget, so before this gate existed
    a fingerprint-identical duplicate was selected whenever there was room.

    Why it is off: on pairs that are distinct *by construction* -- an inverted
    comparison, a changed integer literal, one differing subject noun in an
    otherwise identical string -- the bound reaches 0.93 to 0.96. A gate at 0.90
    drops them. The region above that is safe and was measured inert, so the
    safe-and-useful window is empty. The cause is not tuning: Hamming distance
    over trigram features separates edits by fragment *length*, not by
    significance, so it cannot tell a redundant copy from a semantic inversion
    at any width (see ``entroly-engine/src/dedup.rs``).

    Enable it only if you know your duplicates are exact, and keep it above
    ``knapsack_sds::HARD_NEGATIVE_CEILING``. Measure both directions with
    ``python -m bench.redundancy``."""

    # ── Predictive Pre-fetch ────────────────────────────────────────────
    prefetch_depth: int = 2
    """How many hops in the call graph to pre-fetch."""

    max_prefetch_fragments: int = 10
    """Maximum fragments to pre-fetch per symbol lookup."""

    # ── Checkpoint ──────────────────────────────────────────────────────
    checkpoint_dir: Path = field(default_factory=lambda: _project_checkpoint_dir())
    """Directory for persisting checkpoint state (project-isolated)."""

    auto_checkpoint_interval: int = 5
    """Auto-checkpoint every N tool calls."""

    use_persistent_index: bool = True
    """Controls the shared warm-start index at `<checkpoint_dir>/index.json.gz`.

    When True (production default), EntrolyEngine loads the index on construction
    and writes back on every auto-checkpoint so subsequent sessions warm-start
    instantly.

    When False, the engine neither reads nor writes the shared index — it is
    fully ephemeral. Use this for isolated engines (tests, probes, multi-tenant
    workers, anything where state from another session would contaminate
    results, or where saving could corrupt another caller's state).
    """

    # ── Server ──────────────────────────────────────────────────────────
    server_name: str = "entroly"
    server_version: str = field(
        default_factory=lambda: (
            __import__("entroly", fromlist=["__version__"]).__version__
        )
    )


def resolve_tuning_kwargs(cfg: dict) -> dict:
    """Map a ``tuning_config`` dict to ``EntrolyConfig`` keyword arguments.

    `entroly autotune` writes the **nested** schema produced by
    ``bench/evaluate.py`` (``{"weights": {"recency": ...}, "decay": {...}}``).
    Earlier builds of the runtime loader read **flat** keys
    (``weight_recency``), so autotuned values were silently dropped and the
    engine always fell back to defaults. This bridges both: nested wins, flat
    is honoured for back-compat, and any missing / non-numeric / out-of-range
    value falls back to the ``EntrolyConfig`` default (never raises).

    Only the six fields the runtime engine actually consumes are mapped (the
    four knapsack weights + the two recency-decay params). ``knapsack`` /
    ``ios`` / ``dedup`` tuning keys have no corresponding runtime-engine wiring
    yet, so they are intentionally ignored here rather than mis-mapped.
    """
    if not isinstance(cfg, dict):
        cfg = {}
    # Read field defaults without instantiating EntrolyConfig (avoids the
    # checkpoint-dir mkdir side effect — this is a pure dict→dict mapper).
    _f = EntrolyConfig.__dataclass_fields__

    def _d(name):
        return _f[name].default

    weights = cfg.get("weights") if isinstance(cfg.get("weights"), dict) else {}
    decay = cfg.get("decay") if isinstance(cfg.get("decay"), dict) else {}
    knapsack = cfg.get("knapsack") if isinstance(cfg.get("knapsack"), dict) else {}
    dedup = cfg.get("dedup") if isinstance(cfg.get("dedup"), dict) else {}
    ios = cfg.get("ios") if isinstance(cfg.get("ios"), dict) else {}

    def pick(nested, flat_key, default, cast, lo, hi):
        # Prefer the nested autotune key, then the legacy flat key, then default.
        val = nested
        if val is None:
            val = cfg.get(flat_key)
        if val is None or isinstance(val, bool):
            return default
        if cast is int and isinstance(val, float) and not val.is_integer():
            return default
        try:
            val = cast(val)
        except (TypeError, ValueError, OverflowError):
            return default
        if isinstance(val, float) and not math.isfinite(val):
            return default
        if val < lo or val > hi:
            return default
        return val

    return {
        # ── knapsack scoring weights ──
        "weight_recency": pick(
            weights.get("recency"),
            "weight_recency",
            _d("weight_recency"),
            float,
            0.0,
            1.0,
        ),
        "weight_frequency": pick(
            weights.get("frequency"),
            "weight_frequency",
            _d("weight_frequency"),
            float,
            0.0,
            1.0,
        ),
        "weight_semantic_sim": pick(
            weights.get("semantic_sim"),
            "weight_semantic_sim",
            _d("weight_semantic_sim"),
            float,
            0.0,
            1.0,
        ),
        "weight_entropy": pick(
            weights.get("entropy"),
            "weight_entropy",
            _d("weight_entropy"),
            float,
            0.0,
            1.0,
        ),
        # ── decay ──
        "decay_half_life_turns": pick(
            decay.get("half_life_turns"),
            "decay_half_life_turns",
            _d("decay_half_life_turns"),
            int,
            1,
            1000,
        ),
        "min_relevance_threshold": pick(
            decay.get("min_relevance_threshold"),
            "min_relevance_threshold",
            _d("min_relevance_threshold"),
            float,
            0.0,
            1.0,
        ),
        # ── knapsack exploration ──
        "exploration_rate": pick(
            knapsack.get("exploration_rate"),
            "exploration_rate",
            _d("exploration_rate"),
            float,
            0.0,
            1.0,
        ),
        # ── dedup (Hamming distance, int) ──
        "dedup_hamming_threshold": pick(
            dedup.get("hamming_threshold"),
            "hamming_threshold",
            _d("dedup_hamming_threshold"),
            int,
            0,
            64,
        ),
        # ── IOS resolution factors ──
        "ios_skeleton_info_factor": pick(
            ios.get("skeleton_info_factor"),
            "ios_skeleton_info_factor",
            _d("ios_skeleton_info_factor"),
            float,
            0.0,
            1.0,
        ),
        "ios_reference_info_factor": pick(
            ios.get("reference_info_factor"),
            "ios_reference_info_factor",
            _d("ios_reference_info_factor"),
            float,
            0.0,
            1.0,
        ),
        "ios_diversity_floor": pick(
            ios.get("diversity_floor"),
            "ios_diversity_floor",
            _d("ios_diversity_floor"),
            float,
            0.0,
            1.0,
        ),
    }
