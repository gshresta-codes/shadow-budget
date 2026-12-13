"""MCP server exposing the Shadow Budget tools.

Two ways to run it:
  * stdio, for Claude Desktop / Claude Code on your own machine:
        python -m shadow_budget.mcp_server
  * streamable HTTP, mounted at /mcp by the web app (shadow_budget/api.py),
    so anyone can add the public deploy as a remote MCP server.
"""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from shadow_budget import tools

INSTRUCTIONS = (
    "Read-only tools over Canadian federal procurement contracts (open.canada.ca "
    "proactive disclosure) with anomaly flags. Cite reference numbers. "
    + tools.DISCLAIMER
)

server = MCPServer(name="shadow-budget", title="Shadow Budget", instructions=INSTRUCTIONS)

_read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                             idempotentHint=True, openWorldHint=False)
for fn in tools.TOOLS:
    server.add_tool(fn, annotations=_read_only)


if __name__ == "__main__":
    server.run("stdio")
