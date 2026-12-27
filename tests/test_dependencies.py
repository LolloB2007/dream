"""Dependency-floor regressions.

These guard the minimum versions in pyproject.toml against the imports the
code actually makes, so a fresh install can never pick a release that lacks a
module Dream imports.
"""

from __future__ import annotations

import tomllib
from pathlib import Path


# dream/mcp_server.py does `from mcp.server.mcpserver import MCPServer`. That
# module first shipped in mcp 2.0.0: the 1.30.0 wheel has no
# mcp/server/mcpserver, while the 2.0.0 wheel does (checked against the
# published wheels on PyPI). A floor below 2.0 would let an install pull an
# mcp without the module and break the import at startup.
_MCP_SERVER_SINCE = (2, 0)


def test_mcp_dependency_floor_supports_mcpserver():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    mcp_specs = [d for d in deps if d.startswith("mcp")]
    assert len(mcp_specs) == 1, f"expected exactly one mcp dependency, got {mcp_specs}"
    spec = mcp_specs[0]
    assert ">=" in spec, f"mcp dependency {spec!r} declares no floor"
    floor = spec.split(">=", 1)[1].strip()
    parts = floor.split(".")
    major = int(parts[0])
    minor = int(parts[1]) if len(parts) > 1 else 0
    assert (major, minor) >= _MCP_SERVER_SINCE, (
        f"mcp floor {floor!r} is too low: mcp.server.mcpserver needs mcp>=2.0"
    )