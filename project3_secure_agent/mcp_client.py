"""MCP client adapters supporting both real stdio subprocess transport and fast in-process calls."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, Protocol

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import Tool as MCPTool


class MCPBackend(Protocol):
    """Unified interface over stdio MCP ClientSession and in-process MCPServer."""

    def list_tools(self) -> list[MCPTool]:
        ...

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        ...


def _parse_call_result(result: Any) -> dict[str, Any]:
    """Extract structured dict or text payload from an MCP CallToolResult."""
    structured = getattr(result, "structured_content", None)
    if structured is None:
        structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        return structured
    content = getattr(result, "content", None) or []
    for item in content:
        text = getattr(item, "text", None)
        if text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
                return {"result": parsed}
            except json.JSONDecodeError:
                return {"text": text}
    return {"raw": str(result)}


class InProcessMCPBackend:
    """Calls the real MCP 2.x `MCPServer` directly in-process for fast deterministic execution."""

    def __init__(self) -> None:
        from project3_secure_agent.mcp_server import build_mcp_server

        self.server = build_mcp_server()

    def list_tools(self) -> list[MCPTool]:
        return asyncio.run(self.server.list_tools())

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        res = asyncio.run(self.server.call_tool(name, arguments))
        return _parse_call_result(res)


class StdioMCPBackend:
    """Connects to `project3_secure_agent.mcp_server` over real MCP stdio JSON-RPC transport."""

    def __init__(self, python_executable: str | None = None) -> None:
        self.python_executable = python_executable or sys.executable

    def _server_params(self) -> StdioServerParameters:
        return StdioServerParameters(
            command=self.python_executable,
            args=["-m", "project3_secure_agent.mcp_server"],
        )

    def list_tools(self) -> list[MCPTool]:
        async def _run() -> list[MCPTool]:
            async with stdio_client(self._server_params()) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.list_tools()
                    return list(res.tools)

        return asyncio.run(_run())

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        async def _run() -> dict[str, Any]:
            async with stdio_client(self._server_params()) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.call_tool(name, arguments)
                    return _parse_call_result(res)

        return asyncio.run(_run())
