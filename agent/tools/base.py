"""
Base classes for declarative tools.

The structure mirrors the tool pattern used in the Articraft agent: each tool
advertises an OpenAI-style schema, validates raw LLM arguments into a typed
params model, then builds an invocation object that performs the work.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict

TParams = TypeVar("TParams")
TResult = TypeVar("TResult")
TToolParamsModel = TypeVar("TToolParamsModel", bound=BaseModel)

ToolSchema = dict[str, Any]


def make_tool_schema(
    name: str,
    description: str,
    parameters: dict[str, Any] | None = None,
    required: list[str] | None = None,
) -> ToolSchema:
    """Create an OpenAI-compatible function tool schema."""

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": parameters or {},
                "required": required or [],
                "additionalProperties": False,
            },
        },
    }


class ToolResult:
    """Result returned by a tool invocation."""

    def __init__(
        self,
        output: Any = None,
        error: str | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        self.output = output
        self.error = error
        self.tool_call_id = tool_call_id

    def is_success(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.tool_call_id:
            result["tool_call_id"] = self.tool_call_id
        if self.error:
            result["error"] = self.error
        else:
            result["result"] = self.output
        return result


class ToolParamsModel(BaseModel):
    """Strict parameter model for public tool-call arguments."""

    model_config = ConfigDict(extra="forbid")


def validate_tool_params(
    model_cls: type[TToolParamsModel],
    params: dict[str, Any],
) -> TToolParamsModel:
    """Validate tool params, treating explicit nulls as omitted defaults."""

    normalized_params = {key: value for key, value in params.items() if value is not None}
    return model_cls(**normalized_params)


class BaseToolInvocation(ABC, Generic[TParams, TResult]):
    """Executable invocation built from validated tool params."""

    def __init__(self, params: TParams) -> None:
        self.params = params

    @abstractmethod
    def get_description(self) -> str:
        """Human-readable description of this invocation."""

    @abstractmethod
    async def execute(self) -> ToolResult:
        """Execute the tool and return a result."""


class BaseDeclarativeTool(ABC):
    """Declarative tool that can be advertised to and called by an LLM."""

    def __init__(self, name: str, schema: ToolSchema) -> None:
        self.name = name
        self.schema = schema

    @abstractmethod
    async def build(self, params: dict[str, Any]) -> BaseToolInvocation:
        """Validate raw LLM arguments and build an invocation."""
