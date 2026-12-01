"""Start the MCP server against the real ``mcp`` SDK, not the test mock.

Every other test in this package injects a mock ``FastMCP`` that accepts any
constructor argument, which hid that the server could not start with the
real SDK (a ``version=`` argument that 1.x rejects, and the 2.x rename to
``MCPServer``). This test runs in a subprocess so the autouse mock in
``conftest.py`` never reaches it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

EXPECTED_TOOLS = {
    "mltk_scan", "mltk_test", "mltk_list", "mltk_eval", "mltk_dataset",
    "mltk_report", "mltk_suggest", "mltk_experiment", "mltk_workflow",
    "mltk_create_pr", "mltk_create_issue", "mltk_container_scan",
    "mltk_import",
}

_PROBE = textwrap.dedent(
    """
    import asyncio, importlib.util, json, sys
    if importlib.util.find_spec("mcp") is None:
        print(json.dumps({"sdk": None}))
        sys.exit(0)
    import importlib.metadata as md
    from mltk.mcp.server import create_server

    async def main():
        server = create_server()
        tools = await server.list_tools()
        result = await server.call_tool("mltk_workflow", {})
        # 1.x returns (content, structured); 2.x returns CallToolResult.
        if isinstance(result, tuple):
            result = result[0]
        content = getattr(result, "content", result)
        return [t.name for t in tools], json.loads(content[0].text)

    names, workflow = asyncio.run(main())
    print(json.dumps({
        "sdk": md.version("mcp"),
        "tools": names,
        "workflow": workflow,
    }))
    """
)


def test_server_starts_with_the_installed_sdk() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    if report["sdk"] is None:
        if os.environ.get("CI"):
            pytest.fail(
                "the mcp SDK is not installed in CI; the test install "
                "must include the mcp extra"
            )
        pytest.skip("mcp SDK not installed (pip install \"mlspec[mcp]\")")

    assert set(report["tools"]) == EXPECTED_TOOLS
    assert len(report["tools"]) == 13
    assert report["workflow"]["status"] == "ok"
    assert report["workflow"]["tool_count"] == 13
