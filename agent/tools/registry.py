"""Tool registry for managing tools available to the layout agent."""

from __future__ import annotations

from typing import Any

from tools.base import BaseDeclarativeTool, BaseToolInvocation, ToolSchema


class ToolRegistry:
    """Registry for declarative tools."""

    def __init__(self, tools: list[BaseDeclarativeTool]) -> None:
        self.tools = {tool.name: tool for tool in tools}

    def get_tool(self, name: str) -> BaseDeclarativeTool | None:
        return self.tools.get(name)

    def get_all_tool_names(self) -> list[str]:
        return list(self.tools.keys())

    def get_tool_schemas(self) -> list[ToolSchema]:
        return [tool.schema for tool in self.tools.values()]

    async def build_invocation(
        self,
        name: str,
        params: dict[str, Any],
    ) -> BaseToolInvocation | None:
        tool = self.get_tool(name)
        if tool is None:
            return None
        return await tool.build(params)
