"""Contracts against the built native wheel, rather than a fake adapter."""

import pytest

core = pytest.importorskip("entroly_core")


def test_native_memory_export_roundtrips_and_is_agent_scoped():
    manager = core.MemoryManager()
    own = manager.remember(1, "Auth timeout was fixed in auth.py", .9)
    other = manager.remember(2, "Billing uses decimal rounding", .9)
    recalled = manager.recall(1, 128)
    assert own in {item["id"] for item in recalled}
    assert other not in {item["id"] for item in recalled}
    assert sum(item["tokens"] for item in recalled) <= 128
    assert isinstance(manager.stats(), dict)


def test_native_skewed_allocations_and_replaced_agents_stay_bounded():
    for count in range(2, 7):
        for extra in (0, 1, 50, 1000):
            budget = count * 128 + extra
            allocator = core.NkbeAllocator(global_budget=budget)
            for index in range(count):
                allocator.register_agent(str(index), 1000. if index == 0 else .001, 128)
            result = allocator.allocate()
            assert len(result) == count
            assert sum(item["budget"] for item in result.values()) <= budget
            assert all(item["budget"] >= 128 for item in result.values())
    allocator = core.NkbeAllocator(global_budget=1024)
    allocator.register_agent("same", 1., 1024)
    allocator.register_agent("same", 2., 1024)
    assert allocator.allocate()["same"]["budget"] == 1024


def test_native_infeasible_minima_raise_instead_of_returning_quotas():
    allocator = core.NkbeAllocator(global_budget=1000)
    allocator.register_agent("a", 1., 1024)
    with pytest.raises(ValueError, match="minima"):
        allocator.allocate()
