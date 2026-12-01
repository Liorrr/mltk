"""Tests for MCP server factory and tool registration."""
from __future__ import annotations

import importlib
import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from ._helpers import import_server, make_fastmcp_mock, registered_tools


@contextmanager
def _swapped_modules(
    replacements: dict[str, types.ModuleType | None],
) -> Iterator[None]:
    """Set ``sys.modules`` entries (None blocks an import), then restore.

    Restores before the autouse fixture's own teardown runs, so no mock
    outlives the test.
    """
    saved = {name: sys.modules.get(name, _ABSENT) for name in replacements}
    sys.modules.update(replacements)  # type: ignore[arg-type]
    try:
        yield
    finally:
        for name, orig in saved.items():
            if orig is _ABSENT:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig  # type: ignore[assignment]


_ABSENT = object()


def _reloaded_server():
    """Re-run ``mltk.mcp.server``'s module code against ``sys.modules``.

    ``import_server()`` returns the ``mltk.mcp.server`` attribute of the
    package, whose SDK import already ran, so a test that changes the SDK
    layout must drop both references and import the module again.
    """
    import mltk.mcp as package

    sys.modules.pop("mltk.mcp.server", None)
    if hasattr(package, "server"):
        delattr(package, "server")
    return importlib.import_module("mltk.mcp.server")

EXPECTED_TOOLS = {
    "mltk_scan",
    "mltk_test",
    "mltk_list",
    "mltk_eval",
    "mltk_dataset",
    "mltk_report",
    "mltk_suggest",
    "mltk_experiment",
    "mltk_create_pr",
    "mltk_create_issue",
    "mltk_workflow",
    "mltk_container_scan",
    "mltk_import",
}


class TestServerCreation:
    """Verify create_server() produces a correctly wired FastMCP instance."""

    def test_create_server_returns_instance(self, mcp_server):
        # SCENARIO: Call create_server() via the fixture.
        # WHY: Smoke-test that the factory doesn't crash.
        # EXPECTED: A non-None server object.
        assert mcp_server is not None

    def test_server_name_is_mltk(self, mcp_server):
        # SCENARIO: Inspect server identity.
        # WHY: MCP clients discover servers by name.
        # EXPECTED: name == "mltk".
        assert mcp_server.name == "mltk"

    def test_v1_constructor_gets_no_version_or_description(self, mcp_server):
        # SCENARIO: The mock has the mcp 1.x layout (mcp.server.fastmcp).
        # WHY: The real 1.x FastMCP rejects version= and description= with
        #   TypeError, so passing them kept the server from starting.
        # EXPECTED: Only the description, as instructions.
        assert "version" not in mcp_server._kwargs
        assert "description" not in mcp_server._kwargs
        assert mcp_server._kwargs.get("instructions")

    def test_v2_constructor_gets_version_and_description(self):
        # SCENARIO: Only mcp.server.mcpserver exists (the mcp 2.x layout).
        # WHY: 2.x renamed FastMCP to MCPServer, which takes version=.
        # EXPECTED: MCPServer gets the mltk version and the description.
        from mltk import __version__

        mcpserver_mod = types.ModuleType("mcp.server.mcpserver")
        mcpserver_mod.MCPServer = make_fastmcp_mock()  # type: ignore[attr-defined]
        with _swapped_modules({
            "mcp.server.fastmcp": None,
            "mcp.server.mcpserver": mcpserver_mod,
        }):
            try:
                server = _reloaded_server().create_server()
            finally:
                registered_tools.clear()
        _reloaded_server()  # back to the 1.x mock for later tests
        assert server._kwargs["version"] == __version__
        assert server._kwargs["description"]
        assert set(server._tools) == EXPECTED_TOOLS

    def test_missing_sdk_names_the_install_and_the_cause(self):
        # SCENARIO: Neither SDK layout imports.
        # EXPECTED: ImportError with the install hint and the import error.
        with _swapped_modules({
            "mcp.server.fastmcp": None,
            "mcp.server.mcpserver": None,
        }):
            module = _reloaded_server()
            with pytest.raises(ImportError, match=r"1\.21\.1 or later") as exc:
                module.create_server()
        _reloaded_server()  # back to the 1.x mock for later tests
        assert 'pip install "mlspec[mcp]"' in str(exc.value)
        assert "mcp.server.fastmcp" in str(exc.value)

    def test_all_thirteen_tools_registered(self, mcp_server):
        # SCENARIO: Verify the full tool set.
        # WHY: Missing tools break agent workflows.
        # EXPECTED: Exactly the 13 expected tool names.
        assert set(mcp_server._tools.keys()) == EXPECTED_TOOLS

    def test_tool_names_have_mltk_prefix(self, mcp_server):
        # SCENARIO: Check naming convention.
        # WHY: Prefix prevents collisions with other MCP servers.
        # EXPECTED: Every tool name starts with "mltk_".
        for name in mcp_server._tools:
            assert name.startswith("mltk_"), f"{name!r} missing prefix"

    def test_tool_functions_are_callable(self, mcp_server):  # noqa: ARG002
        # SCENARIO: Verify registered values are real functions.
        # WHY: Non-callable entries would fail at invocation time.
        # EXPECTED: All values in registered_tools are callable.
        for name, fn in registered_tools.items():
            assert callable(fn), f"{name!r} is not callable"

    def test_run_server_exists(self):
        # SCENARIO: Check the public entry-point function.
        # WHY: mltk CLI calls run_server() to start MCP mode.
        # EXPECTED: server module exposes a callable run_server.
        server = import_server()
        assert hasattr(server, "run_server")
        assert callable(server.run_server)
