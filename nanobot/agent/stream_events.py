"""Streaming event definitions for ReAct agent."""

from dataclasses import dataclass
from typing import Any, Literal


@dataclass
class ContentDeltaEvent:
    """Event for LLM content delta."""
    delta: str
    type: Literal["content_delta"] = "content_delta"


@dataclass
class ToolCallStartEvent:
    """Event when a tool call starts."""
    tool_name: str
    tool_arguments: dict[str, Any]
    type: Literal["tool_call_start"] = "tool_call_start"


@dataclass
class ToolCallEndEvent:
    """Event when a tool call ends."""
    tool_name: str
    tool_result: Any
    type: Literal["tool_call_end"] = "tool_call_end"


@dataclass
class IterationStartEvent:
    """Event when a new iteration starts."""
    iteration: int
    type: Literal["iteration_start"] = "iteration_start"


@dataclass
class IterationEndEvent:
    """Event when an iteration ends."""
    iteration: int
    type: Literal["iteration_end"] = "iteration_end"


@dataclass
class DoneEvent:
    """Event when the entire process is done."""
    final_content: str
    type: Literal["done"] = "done"


@dataclass
class ProviderToolCallCompleteEvent:
    """Internal event from provider when tool calls are complete."""
    tool_calls: list[Any]
    content: str | None = None
    type: Literal["provider_tool_call_complete"] = "provider_tool_call_complete"


# Union type for all events
StreamEvent = (
    ContentDeltaEvent
    | ToolCallStartEvent
    | ToolCallEndEvent
    | IterationStartEvent
    | IterationEndEvent
    | DoneEvent
    | ProviderToolCallCompleteEvent
)
