"""Real MCP client/server transport with temporary project and state."""

import asyncio
import json

import pytest

from entroly.server import create_mcp_server


@pytest.fixture
def project(tmp_path, monkeypatch):
    folder = tmp_path / "workspace"
    folder.mkdir()
    monkeypatch.setenv("ENTROLY_SOURCE", str(folder))
    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ENTROLY_TASK_DREAM", "0")
    monkeypatch.setenv("ENTROLY_MCP_TRANSPORT", "stdio")
    monkeypatch.setenv("ENTROLY_CLOSED_RSI", "experimental")
    monkeypatch.setenv("ENTROLY_MCP_PROFILE", "full")
    return folder


@pytest.mark.parametrize("value", [None, "1", "true", "experimental "])
def test_absent_by_default_and_on_unknown_modes(project, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("ENTROLY_CLOSED_RSI")
    else:
        monkeypatch.setenv("ENTROLY_CLOSED_RSI", value)
    mcp, _ = create_mcp_server()
    assert "closed_rsi_status" not in mcp._tool_manager._tools


def test_no_shared_preview_or_scope_expansion(project, monkeypatch):
    server, engine = create_mcp_server(allowed_tools={"optimize_context"})
    assert set(server._tool_manager._tools) == {"optimize_context"}
    shared, _ = create_mcp_server(engine=engine)
    assert "closed_rsi_status" not in shared._tool_manager._tools
    monkeypatch.setenv("ENTROLY_MCP_TRANSPORT", "sse")
    remote, _ = create_mcp_server()
    assert "closed_rsi_status" not in remote._tool_manager._tools


@pytest.mark.parametrize("profile", ["public", "full"])
def test_scoped_read_and_test_result_over_mcp(monkeypatch, project, profile):
    from mcp.shared.memory import create_connected_server_and_client_session

    monkeypatch.setenv("ENTROLY_MCP_PROFILE", profile)
    mcp, engine = create_mcp_server()
    files = {
        "plum.py": "def plum_price(price):\n    return price * 3\n",
        "basket.py": "class Basket:\n    fruit = 'plum'\n    def capacity(self):\n        return 42\n",
    }
    for name, text in files.items():
        (project / name).write_bytes(text.encode("utf8"))
        engine.ingest_fragment(text, "file:" + name)

    async def exercise():
        async with create_connected_server_and_client_session(mcp) as client:

            async def call(name, **args):
                response = await client.call_tool(name, args)
                assert not response.isError, response.content
                return response.content[0].text

            names = {t.name for t in (await client.list_tools()).tools}
            assert "closed_rsi_status" in names
            read = "read_source_file" if profile == "public" else "smart_read"
            result = json.loads(
                await call(
                    "optimize_context",
                    token_budget=8000,
                    query="calculate plum price in basket",
                )
            )
            key = result["request_id"]
            status = json.loads(await call("closed_rsi_status"))
            assert status["pending"] == 1, result.get("selected_fragments")
            name = result["selected_fragments"][1]["source"].removeprefix("file:")
            assert (
                await call(read, file_path=name, resolution="full", read_scope=key)
                == files[name]
            )
            assert (
                json.loads(
                    await call("record_test_result", request_id=key, passed=True)
                )["status"]
                == "recorded"
            )
            status = await call("closed_rsi_status")
            for private in [key, "plum", "basket", str(project)]:
                assert private not in status
            report = json.loads(status)
            assert report["examples"] == 1 and report["pending"] == 0
            assert report["fixed_hits"] == 0
            assert report["extra_model_calls"] == 0
            assert report["production_applied"] is False
            await call("record_test_result", request_id=key, passed=True)
            assert json.loads(await call("closed_rsi_status")) == report
            second = json.loads(
                await call(
                    "optimize_context",
                    token_budget=8000,
                    query="check basket capacity for plum",
                )
            )
            rid = second["request_id"]
            await call(read, file_path=name, resolution="full", read_scope=rid)
            await call("record_test_result", request_id=rid, passed=False)
            await call("record_test_result", request_id=rid, passed=True)
            final = json.loads(await call("closed_rsi_status"))
            assert final["examples"] == 1
            assert final["skipped"] == 1
            assert final["pending"] == 0

    asyncio.run(exercise())
