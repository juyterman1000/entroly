"""Entroly Memory Fabric — one public orchestration layer for agent memory.

MemoryOS is the stable local runtime. The Fabric wraps it with capability
introspection and safe extension points for the deeper memory ecosystem:

- built-in MemoryOS for local safety, budget-aware recall, receipts, save/load,
- production Python fallback kernels for IPC, compliance, and pollination,
- optional hippocampus-sharp-memory bridge for cross-session long-term memory,
- optional native Rust kernels when the installed entroly_core wheel exports them,
- future Federation hooks for privacy-preserving shared learning.

The key product contract is that applications can depend on this class today
without caring which optional memory engines are installed. Capabilities are
reported explicitly instead of being hidden behind import side effects.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

from .memory import MemoryContext, MemoryOS, MemoryTier, SafetyPolicy, TemporalClass, _extract_entities
from .memory_kernels import ComplianceKernel, PollinationKernel, SchipcBus
from .memory_graph import MemoryGraph
from .write_gate import WriteGate
from .hybrid_retriever import HybridRetriever

MemoryLayerStatus = Literal[
    "active",
    "available",
    "optional",
    "internal",
    "missing",
    "disabled",
]


@dataclass(slots=True)
class MemoryLayer:
    """Capability record for one layer of the Entroly memory stack."""

    name: str
    status: MemoryLayerStatus
    role: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(slots=True)
class FabricRecall:
    """Unified recall result returned by MemoryFabric.recall()."""

    context: MemoryContext
    long_term: list[dict[str, object]] = field(default_factory=list)
    layers: list[MemoryLayer] = field(default_factory=list)
    graph_memories: list[str] = field(default_factory=list)
    hybrid_scored: list[dict[str, object]] = field(default_factory=list)

    def as_text(self) -> str:

        blocks: list[str] = []
        if self.context.as_text():
            blocks.append(self.context.as_text())
        if self.long_term:
            rendered = []
            for idx, mem in enumerate(self.long_term, start=1):
                source = mem.get("source", "long_term_memory")
                retention = mem.get("retention", "?")
                content = mem.get("content", "")
                rendered.append(
                    f"[long-term:{idx} source={source} "
                    f"retention={retention}]\n{content}"
                )
            blocks.append("\n\n".join(rendered))
        return "\n\n".join(blocks)

    def receipt(self) -> dict[str, object]:
        rcpt = {
            "memory_os": self.context.receipt(),
            "long_term": self.long_term,
            "layers": [layer.as_dict() for layer in self.layers],
        }
        if self.graph_memories:
            rcpt["graph_memories"] = self.graph_memories
        if self.hybrid_scored:
            rcpt["hybrid_scored"] = self.hybrid_scored
        return rcpt


class MemoryFabric:
    """Unified public facade over Entroly's memory ecosystem.

    Native kernels are preferred for speed. Dependency-free Python kernels are
    used only as the production baseline when a native wheel does not export a
    given kernel yet.
    """

    def __init__(
        self,
        *,
        default_budget: int = 4096,
        max_entries: int = 50_000,
        max_tokens: int = 500_000,
        safety_policy: SafetyPolicy = "block",
        enable_long_term: bool = True,
        enable_native: bool = True,
        enable_builtin_kernels: bool = True,
        enable_write_gate: bool = False,
    ) -> None:
        self.memory_os = MemoryOS(
            default_budget=default_budget,
            max_entries=max_entries,
            max_tokens=max_tokens,
            safety_policy=safety_policy,
        )
        self.graph = MemoryGraph()
        self.write_gate = WriteGate(self.memory_os)
        self.hybrid_retriever = HybridRetriever(self.memory_os, graph=self.graph)
        self.enable_write_gate = enable_write_gate
        self._long_term = None
        self._native_memory_cls = None
        self._native_memory = None
        self._ipc_kernel = None
        self._compliance_kernel = None
        self._pollination_kernel = None
        self._kernel_origins: dict[str, str] = {}
        self._long_term_error: str | None = None
        self._native_error: str | None = None
        self._native_errors: dict[str, str] = {}
        self._enable_long_term = enable_long_term
        self._enable_native = enable_native
        self._enable_builtin_kernels = enable_builtin_kernels

        if enable_long_term:
            self._init_long_term()
        if enable_native:
            self._init_native_kernels()
        if enable_builtin_kernels:
            self._init_builtin_kernels()

    @classmethod
    def load(cls, path: str | os.PathLike[str], **kwargs: object) -> "MemoryFabric":
        fabric = cls(**kwargs)
        fabric.memory_os = MemoryOS.load(path)
        fabric.graph = MemoryGraph()
        fabric.write_gate = WriteGate(fabric.memory_os)
        fabric.hybrid_retriever = HybridRetriever(fabric.memory_os, graph=fabric.graph)
        for entry in list(fabric.memory_os._entries.values()):
            if entry.entities:
                if entry.supersedes:
                    fabric.graph.supersede_memory(entry.supersedes, entry.id)
                fabric.graph.index_memory(entry.id, list(entry.entities), content=entry.content)
        return fabric

    def save(self, path: str | os.PathLike[str]) -> Path:
        return self.memory_os.save(path)

    def remember(
        self,
        content: str,
        *,
        agent_id: str = "default",
        importance: float = 0.5,
        tier: MemoryTier = "working",
        source: str = "manual",
        tags: Iterable[str] | None = None,
        safety_policy: SafetyPolicy | None = None,
        temporal_class: TemporalClass | None = None,
        supersedes: str | None = None,
        enforce_gate: bool | None = None,
    ) -> str:
        """Store memory in the stable local MemoryOS layer and auto-index into graph."""
        should_gate = self.enable_write_gate if enforce_gate is None else enforce_gate
        if should_gate:
            decision = self.write_gate.should_commit(content, agent_id=agent_id)
            if not decision.commit:
                if decision.nearest_memory_id:
                    return decision.nearest_memory_id
                raise ValueError(f"memory rejected by write gate: {decision.reason}")

        mem_id = self.memory_os.remember(
            content,
            agent_id=agent_id,
            importance=importance,
            tier=tier,
            source=source,
            tags=tags,
            safety_policy=safety_policy,
            temporal_class=temporal_class,
            supersedes=supersedes,
        )

        entry = self.memory_os._entries.get(mem_id)
        if entry is not None and entry.entities:
            if supersedes:
                self.graph.supersede_memory(supersedes, mem_id)
            self.graph.index_memory(mem_id, list(entry.entities), content=content)

        self.write_gate.register_committed(mem_id, content)

        return mem_id

    def remember_long_term(
        self,
        content: str,
        *,
        source: str = "manual",
        importance: float = 0.7,
    ) -> dict[str, object]:
        """Mirror one already-approved memory into optional Hippocampus LTM.

        This does not replace MemoryOS persistence and should only be used when
        the caller has already enforced its own privacy scope.  The current
        Hippocampus adapter is global rather than agent-partitioned.
        """
        text = str(content or "").strip()
        if not text:
            raise ValueError("long-term memory content cannot be empty")
        if self._long_term is None or not getattr(self._long_term, "active", False):
            return {
                "remembered": False,
                "reason": "hippocampus_unavailable",
                "count": 0,
            }
        bounded_importance = max(0.0, min(1.0, float(importance)))
        fragment_id = "memory_fabric_long_term_" + hashlib.sha256(
            f"{source}\0{text}".encode("utf-8")
        ).hexdigest()[:24]
        try:
            count = int(
                self._long_term.remember_fragments(
                    [
                        {
                            "id": fragment_id,
                            "content": text,
                            "source": str(source or "manual"),
                            "entropy_score": 0.0,
                            "is_pinned": bounded_importance >= 0.95,
                            "relevance": bounded_importance,
                        }
                    ],
                    selected_ids={fragment_id},
                )
            )
        except Exception as exc:  # pragma: no cover - optional dependency
            self._long_term_error = str(exc)
            return {
                "remembered": False,
                "reason": "hippocampus_error",
                "count": 0,
            }
        return {
            "remembered": count > 0,
            "reason": "hippocampus_active" if count > 0 else "not_stored",
            "count": count,
        }

    def recall(
        self,
        query: str = "",
        *,
        agent_id: str = "default",
        budget: int | None = None,
        tier: MemoryTier | None = None,
        include_shared: bool = True,
        long_term_top_k: int = 5,
        temporal_filter: TemporalClass | None = None,
        use_hybrid: bool = False,
        hybrid_top_k: int = 10,
        traverse_graph: bool = False,
        graph_seeds: list[str] | None = None,
        graph_hops: int = 2,
    ) -> FabricRecall:
        """Recall from MemoryOS, graph traversal, hybrid ranking, and optional LTM."""
        context = self.memory_os.recall(
            query,
            agent_id=agent_id,
            budget=budget,
            tier=tier,
            include_shared=include_shared,
            temporal_filter=temporal_filter,
        )
        long_term: list[dict[str, object]] = []
        if self._long_term is not None and getattr(self._long_term, "active", False) and query:
            try:
                long_term = list(
                    self._long_term.recall_relevant(query, top_k=long_term_top_k)
                )
            except Exception as exc:  # pragma: no cover
                self._long_term_error = str(exc)
                long_term = []

        graph_mems: list[str] = []
        if traverse_graph or (graph_seeds and len(graph_seeds) > 0):
            seeds = graph_seeds if graph_seeds else _extract_entities(query)
            if seeds:
                traversal = self.graph.traverse(seeds, max_hops=graph_hops)
                graph_mems = traversal.memory_ids

        hybrid_results: list[dict[str, object]] = []
        if use_hybrid and query:
            scored = self.hybrid_retriever.recall(
                query,
                agent_id=agent_id,
                top_k=hybrid_top_k,
                include_shared=include_shared,
                graph_hops=graph_hops,
            )
            hybrid_results = [s.to_dict() for s in scored]

        return FabricRecall(
            context=context,
            long_term=long_term,
            layers=self.capabilities(),
            graph_memories=graph_mems,
            hybrid_scored=hybrid_results,
        )

    def send_agent_message(
        self,
        sender_id: int,
        receiver_id: int,
        content: str,
    ) -> dict[str, object]:
        """Send an agent message through compliance and IPC filtering."""
        if self._compliance_kernel is None:
            return {
                "delivered": False,
                "reason": "compliance_gate_unavailable",
                "compliance": {"allowed": None, "reason": "compliance_gate_unavailable"},
                "ipc": None,
                "kernel_origin": "none",
            }

        decision = self._compliance_kernel.check_message(sender_id, receiver_id, content)
        decision_dict = _pyobject_to_dict(decision)
        if decision_dict.get("allowed") is False:
            return {
                "delivered": False,
                "reason": decision_dict.get("reason", "blocked"),
                "compliance": decision_dict,
                "ipc": None,
                "kernel_origin": self._kernel_origins.get("compliance_gate", "unknown"),
            }

        if self._ipc_kernel is None:
            return {
                "delivered": False,
                "reason": "ipc_unavailable",
                "compliance": decision_dict,
                "ipc": None,
                "kernel_origin": "none",
            }

        ipc_result = _pyobject_to_dict(self._ipc_kernel.send(sender_id, receiver_id, content))
        return {
            "delivered": bool(ipc_result.get("delivered")),
            "reason": ipc_result.get("reason", "unknown"),
            "compliance": decision_dict,
            "ipc": ipc_result,
            "kernel_origin": self._kernel_origins.get("schipc", "unknown"),
        }

    def record_agent_lesson(
        self,
        agent_id: str,
        description: str,
        *,
        success: bool = True,
        surprise: float = 0.0,
        domain: str = "general",
    ) -> dict[str, object]:
        """Record a lesson in the pollination kernel."""
        if self._pollination_kernel is None:
            return {"recorded": False, "reason": "pollination_unavailable"}
        self._pollination_kernel.register_agent(agent_id)
        self._pollination_kernel.record_lesson(agent_id, description, success, surprise, domain)
        return {
            "recorded": True,
            "agent_id": agent_id,
            "kernel_origin": self._kernel_origins.get("pollination", "unknown"),
        }

    def share_agent_lessons(self, from_agent: str, to_agent: str) -> dict[str, object]:
        """Share learned lessons through the pollination kernel."""
        if self._pollination_kernel is None:
            return {"shared": False, "reason": "pollination_unavailable", "count": 0}
        self._pollination_kernel.register_agent(from_agent)
        self._pollination_kernel.register_agent(to_agent)
        count = int(self._pollination_kernel.share(from_agent, to_agent))
        return {
            "shared": count > 0,
            "count": count,
            "kernel_origin": self._kernel_origins.get("pollination", "unknown"),
        }

    def reward_agent_share(self, sharer_id: str, receiver_id: str, reward: float) -> None:
        """Reward or penalize a pollination share when available."""
        if self._pollination_kernel is not None:
            self._pollination_kernel.reward(sharer_id, receiver_id, reward)

    def tick(self, count: int = 1) -> None:
        self.memory_os.tick(count)
        if self._long_term is not None:
            for _ in range(max(1, int(count))):
                try:
                    self._long_term.tick()
                except Exception:  # pragma: no cover
                    break
        if self._pollination_kernel is not None:
            for _ in range(max(1, int(count))):
                try:
                    self._pollination_kernel.tick()
                except Exception:  # pragma: no cover
                    break

    def forget(self, threshold: float | None = None) -> int:
        return self.memory_os.forget(threshold)

    def consolidate(self) -> dict[str, object]:
        result: dict[str, object] = {"memory_os_promoted": self.memory_os.consolidate()}
        if self._long_term is not None and getattr(self._long_term, "active", False):
            try:
                result["long_term"] = self._long_term.consolidate()
            except Exception as exc:  # pragma: no cover
                result["long_term_error"] = str(exc)
        return result

    def stats(self) -> dict[str, object]:
        stats: dict[str, object] = {
            "memory_os": self.memory_os.stats(),
            "layers": [layer.as_dict() for layer in self.capabilities()],
            "kernel_origins": dict(self._kernel_origins),
        }
        if self._long_term is not None:
            try:
                stats["long_term"] = self._long_term.stats()
            except Exception as exc:  # pragma: no cover
                stats["long_term"] = {"active": False, "error": str(exc)}
        kernels: dict[str, object] = {}
        if self._native_memory is not None and hasattr(self._native_memory, "stats"):
            kernels["memory_manager"] = _pyobject_to_dict(self._native_memory.stats())
        if self._ipc_kernel is not None:
            kernels["ipc"] = _pyobject_to_dict(self._ipc_kernel.stats())
        if self._compliance_kernel is not None:
            kernels["compliance"] = _pyobject_to_dict(self._compliance_kernel.stats())
        if self._pollination_kernel is not None:
            kernels["pollination"] = _pyobject_to_dict(self._pollination_kernel.stats())
        stats["memory_graph"] = {
            "node_count": len(self.graph._nodes),
            "edge_count": len(self.graph._edges),
        }
        stats["write_gate"] = self.write_gate.receipt.summary()
        stats["hybrid_retriever"] = {"rrf_k": self.hybrid_retriever.rrf_k}
        if kernels:
            stats["kernels"] = kernels
        return stats

    def capabilities(self) -> list[MemoryLayer]:
        layers = [
            MemoryLayer(
                "memory_os",
                "active",
                "public runtime memory",
                "Local safety, budget-aware recall, decay, persistence, and receipts.",
            ),
            MemoryLayer(
                "memory_graph",
                "active",
                "receipt-backed entity graph",
                "Deterministic entity graph with verifiable edge-level Merkle provenance and supersession.",
            ),
            MemoryLayer(
                "write_gate",
                "active",
                "gated memory admission",
                "SimHash redundancy filter, Shannon entropy density, and novelty gates.",
            ),
            MemoryLayer(
                "hybrid_retriever",
                "active",
                "multi-signal recall",
                "Reciprocal Rank Fusion (RRF k=60) over BM25 and entity graph proximity.",
            ),
        ]

        if self._long_term is not None and getattr(self._long_term, "active", False):
            layers.append(
                MemoryLayer(
                    "hippocampus_bridge",
                    "active",
                    "optional long-term memory",
                    "hippocampus-sharp-memory is installed and active.",
                )
            )
        elif self._enable_long_term:
            detail = (
                self._long_term_error
                or "Install hippocampus-sharp-memory to activate cross-session memory."
            )
            layers.append(
                MemoryLayer("hippocampus_bridge", "optional", "optional long-term memory", detail)
            )
        else:
            layers.append(
                MemoryLayer(
                    "hippocampus_bridge",
                    "disabled",
                    "optional long-term memory",
                    "Disabled by configuration.",
                )
            )

        layers.append(self._native_memory_layer())
        layers.append(
            self._kernel_layer(
                "schipc",
                self._ipc_kernel,
                self._kernel_origins.get("schipc"),
                "multi-agent memory traffic",
                "SCHIPC kernel is active.",
                "SCHIPC unavailable; enable built-in kernels or native exports.",
            )
        )
        layers.append(
            self._kernel_layer(
                "compliance_gate",
                self._compliance_kernel,
                self._kernel_origins.get("compliance_gate"),
                "memory safety kernel",
                "Compliance kernel is active.",
                "ComplianceGate unavailable; enable built-in kernels or native exports.",
            )
        )
        layers.append(
            self._kernel_layer(
                "pollination",
                self._pollination_kernel,
                self._kernel_origins.get("pollination"),
                "learned agent lesson sharing",
                "Pollination kernel is active.",
                "Pollination unavailable; enable built-in kernels or native exports.",
            )
        )
        layers.extend(
            [
                MemoryLayer(
                    "federation",
                    "optional",
                    "privacy-preserving shared learning",
                    "FederationClient shares noised archetype weights when enabled.",
                ),
                MemoryLayer(
                    "receipts_witness",
                    "active",
                    "trust and audit layer",
                    "Memory recall can pair with Context Receipts and WITNESS.",
                ),
            ]
        )
        return layers

    def _native_memory_layer(self) -> MemoryLayer:
        if self._native_memory is not None:
            return MemoryLayer(
                "rust_memory_manager",
                "available",
                "native high-scale memory",
                "entroly_core.MemoryManager was detected.",
            )
        if not self._enable_native:
            return MemoryLayer(
                "rust_memory_manager",
                "disabled",
                "native high-scale memory",
                "Disabled by configuration.",
            )
        return MemoryLayer(
            "rust_memory_manager",
            "internal",
            "native high-scale memory",
            self._native_errors.get(
                "rust_memory_manager",
                "Native MemoryManager not exported by installed entroly_core yet.",
            ),
        )

    def _kernel_layer(
        self,
        name: str,
        instance: object | None,
        origin: str | None,
        role: str,
        available_detail: str,
        missing_detail: str,
    ) -> MemoryLayer:
        if instance is not None:
            detail = available_detail if origin == "native" else f"Python fallback active: {available_detail}"
            return MemoryLayer(name, "available", role, detail)
        if not self._enable_native and not self._enable_builtin_kernels:
            return MemoryLayer(name, "disabled", role, "Disabled by configuration.")
        return MemoryLayer(name, "internal", role, self._native_errors.get(name, missing_detail))

    def _init_long_term(self) -> None:
        try:
            from .long_term_memory import LongTermMemory  # noqa: PLC0415

            self._long_term = LongTermMemory()
        except Exception as exc:  # pragma: no cover
            self._long_term_error = str(exc)
            self._long_term = None

    def _init_native_kernels(self) -> None:
        from .native_status import native_status, native_status_message

        status = native_status()
        if not status.ok:
            self._native_error = native_status_message(status, feature="native memory kernels")
            for layer in ("rust_memory_manager", "schipc", "compliance_gate", "pollination"):
                self._native_errors[layer] = self._native_error
            return
        entroly_core = status.module

        self._native_memory = self._instantiate_native(
            entroly_core,
            "MemoryManager",
            "rust_memory_manager",
        )
        if self._native_memory is not None:
            self._kernel_origins["rust_memory_manager"] = "native"
        self._native_memory_cls = getattr(entroly_core, "MemoryManager", None)
        self._ipc_kernel = self._instantiate_native(entroly_core, "IpcBus", "schipc")
        if self._ipc_kernel is not None:
            self._kernel_origins["schipc"] = "native"
        self._compliance_kernel = self._instantiate_native(
            entroly_core,
            "ComplianceGate",
            "compliance_gate",
        )
        if self._compliance_kernel is not None:
            self._kernel_origins["compliance_gate"] = "native"
        self._pollination_kernel = self._instantiate_native(
            entroly_core,
            "PollinationEngine",
            "pollination",
        )
        if self._pollination_kernel is not None:
            self._kernel_origins["pollination"] = "native"

    def _init_builtin_kernels(self) -> None:
        if self._ipc_kernel is None:
            self._ipc_kernel = SchipcBus()
            self._kernel_origins["schipc"] = "python_fallback"
        if self._compliance_kernel is None:
            self._compliance_kernel = ComplianceKernel()
            self._kernel_origins["compliance_gate"] = "python_fallback"
        if self._pollination_kernel is None:
            self._pollination_kernel = PollinationKernel()
            self._kernel_origins["pollination"] = "python_fallback"

    def _instantiate_native(self, module: object, attr: str, layer_name: str) -> object | None:
        cls = getattr(module, attr, None)
        if cls is None:
            self._native_errors[layer_name] = f"entroly_core.{attr} is not exported"
            return None
        try:
            return cls()
        except Exception as exc:  # pragma: no cover
            self._native_errors[layer_name] = str(exc)
            return None


def _pyobject_to_dict(value: Any) -> dict[str, object]:
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "items"):
        return dict(value.items())
    return {"value": value}


__all__ = ["FabricRecall", "MemoryFabric", "MemoryLayer", "MemoryLayerStatus"]
