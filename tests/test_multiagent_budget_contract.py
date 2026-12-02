from types import SimpleNamespace

import pytest

from entroly.context_bridge import CognitiveBus, LODManager, LodTier, NkbeAllocator, SubagentOrchestrator


def test_skewed_feasible_allocations_respect_the_shared_budget():
    for count in range(2, 7):
        for extra in (0, 1, 7, 50, 500, 1000):
            for weights in ([1.] * count, [1000.] + [.001] * (count - 1), [.001] + [1000.] * (count - 1)):
                budget = count * 128 + extra
                allocator = NkbeAllocator(global_budget=budget, min_agent_budget=128)
                for index, weight in enumerate(weights):
                    allocator.register_agent(str(index), weight=weight)
                result = allocator.allocate()
                assert set(result) == {str(index) for index in range(count)}
                assert all(value >= 128 for value in result.values())
                assert sum(result.values()) <= budget, (budget, weights, result)


def test_infeasible_minima_fail_closed_including_one_agent():
    for count in (1, 2):
        allocator = NkbeAllocator(global_budget=1000)
        for index in range(count):
            allocator.register_agent(str(index))
        with pytest.raises(ValueError, match="minima"):
            allocator.allocate()


def test_explicit_zero_minimum_is_not_replaced_with_the_default():
    allocator = NkbeAllocator(global_budget=10)
    allocator.register_agent("a", min_budget=0)
    allocator.register_agent("b", min_budget=0)
    assert sum(allocator.allocate().values()) <= 10


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), 0, -1])
def test_invalid_priorities_are_refused(weight):
    with pytest.raises(ValueError):
        allocator = NkbeAllocator(global_budget=4096)
        allocator.register_agent("a", weight=weight)
        allocator.allocate()


def make_orchestrator(budget=4096):
    ctx = SimpleNamespace(token_budget=budget, load_session_context=lambda **kwargs: kwargs)
    lod = LODManager()
    lod.register("main", initial_tier=LodTier.ACTIVE)
    return SubagentOrchestrator(ctx, lod, CognitiveBus()), lod


def test_child_floor_cannot_overbook_a_parent_and_despawn_releases_it():
    manager, lod = make_orchestrator()
    for index in range(4):
        assert manager.spawn("main", str(index), "task") is not None
    assert manager.spawn("main", "overbooked", "task") is None
    assert "overbooked" not in lod._agents
    manager.despawn("0")
    assert manager.spawn("main", "replacement", "task") is not None


def test_nested_children_use_their_parents_quota():
    manager, _ = make_orchestrator(8192)
    parent = manager.spawn("main", "parent", "task", budget_fraction=.25)
    assert parent["token_budget"] == 2048
    assert manager.spawn("parent", "a", "task") is not None
    assert manager.spawn("parent", "b", "task") is not None
    assert manager.spawn("parent", "c", "task") is None


def test_context_failure_does_not_leave_a_claim_or_subscription():
    manager, lod = make_orchestrator()
    def fail(**kwargs):
        raise RuntimeError("selection failed")
    manager._ctx.load_session_context = fail
    with pytest.raises(RuntimeError):
        manager.spawn("main", "child", "task")
    assert "child" not in lod._agents
    assert "child" not in manager._bus.stats()["subscribers"]


def test_simultaneous_spawns_cannot_reserve_the_same_capacity():
    from concurrent.futures import ThreadPoolExecutor
    import time

    manager, lod = make_orchestrator()
    def load(**kwargs):
        time.sleep(.01)
        return kwargs
    manager._ctx.load_session_context = load
    with ThreadPoolExecutor(max_workers=6) as workers:
        results = list(workers.map(lambda i: manager.spawn("main", str(i), "task"), range(6)))
    assert sum(item is not None for item in results) == 4
    assert len(lod._agents["main"].children) == 4


def test_despawn_releases_descendant_quotas_and_inboxes():
    manager, lod = make_orchestrator(8192)
    manager.spawn("main", "parent", "task", .5)
    manager.spawn("parent", "child", "task")
    manager.despawn("parent")
    assert set(lod._agents) == {"main"}
    assert "child" not in manager._bus.stats()["subscribers"]
    assert manager.spawn("main", "replacement", "task", 1.)["token_budget"] == 8192
