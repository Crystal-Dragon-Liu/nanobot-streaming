"""LiteLLM provider with streaming event support."""

import os
import json
from typing import Any, AsyncGenerator

import litellm
from litellm import acompletion

from nanobot.providers.litellm_provider import LiteLLMProvider
from nanobot.providers.base import LLMResponse, ToolCallRequest
from nanobot.agent.stream_events import (
    StreamEvent,
    ContentDeltaEvent,
    ProviderToolCallCompleteEvent,
)


class LiteLLMProviderStreamEvent(LiteLLMProvider):
    """
    LLM provider using LiteLLM with streaming event support.
    
    Extends LiteLLMProvider to add streaming event capabilities.
    """
    
    async def chat_stream_events(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        print_stream: bool = True,
    ) -> AsyncGenerator[StreamEvent, None]:
        """
        Send a chat completion request with streaming, yields StreamEvent objects.
        
        Args:
            messages: List of message dicts with 'role' and 'content'.
            tools: Optional list of tool definitions.
            model: Model identifier (e.g., 'anthropic/claude-sonnet-4-5').
            max_tokens: Maximum tokens in response.
            temperature: Sampling temperature.
            print_stream: Whether to print the streaming output.
        
        Yields:
            StreamEvent objects as they arrive.
        """
        model = model or self.default_model
        
        if self.is_openrouter and not model.startswith("openrouter/"):
            model = f"openrouter/{model}"
        
        if ("glm" in model.lower() or "zhipu" in model.lower()) and not (
            model.startswith("zhipu/") or 
            model.startswith("zai/") or 
            model.startswith("openrouter/")
        ):
            model = f"zai/{model}"

        if ("moonshot" in model.lower() or "kimi" in model.lower()) and not (
            model.startswith("moonshot/") or model.startswith("openrouter/")
        ):
            model = f"moonshot/{model}"

        if "gemini" in model.lower() and not model.startswith("gemini/"):
            model = f"gemini/{model}"

        if self.is_vllm:
            model = f"hosted_vllm/{model}"
        
        if "kimi-k2.5" in model.lower():
            temperature = 1.0

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        
        if self.api_base:
            kwargs["api_base"] = self.api_base
        
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        
        try:
            full_content = ""
            tool_calls = []
            finish_reason = "stop"
            
            response = await acompletion(**kwargs)
            async for chunk in response:
                if chunk.choices:
                    choice = chunk.choices[0]
                    
                    if hasattr(choice, "finish_reason") and choice.finish_reason:
                        finish_reason = choice.finish_reason
                    
                    if hasattr(choice, "delta") and choice.delta:
                        if hasattr(choice.delta, "content") and choice.delta.content:
                            content_chunk = choice.delta.content
                            full_content += content_chunk
                            if print_stream:
                                print(content_chunk, end="", flush=True)
                            yield ContentDeltaEvent(delta=content_chunk)
                        
                        if hasattr(choice.delta, "tool_calls") and choice.delta.tool_calls:
                            for tc in choice.delta.tool_calls:
                                if hasattr(tc, "index") and tc.index >= len(tool_calls):
                                    tool_calls.append({
                                        "id": "",
                                        "name": "",
                                        "arguments": ""
                                    })
                                
                                idx = tc.index if hasattr(tc, "index") else 0
                                
                                if hasattr(tc, "id") and tc.id:
                                    tool_calls[idx]["id"] = tc.id
                                
                                if hasattr(tc, "function") and tc.function:
                                    if hasattr(tc.function, "name") and tc.function.name:
                                        tool_calls[idx]["name"] = tc.function.name
                                    if hasattr(tc.function, "arguments") and tc.function.arguments:
                                        tool_calls[idx]["arguments"] += tc.function.arguments
            
            # Parse tool calls
            parsed_tool_calls = []
            for tc in tool_calls:
                if tc["name"]:
                    try:
                        args = tc["arguments"]
                        if isinstance(args, str) and args:
                            args = json.loads(args)
                        elif not args:
                            args = {}
                    except json.JSONDecodeError:
                        args = {"raw": tc["arguments"]}
                    
                    parsed_tool_calls.append(ToolCallRequest(
                        id=tc["id"] or "",
                        name=tc["name"],
                        arguments=args,
                    ))
            
            # Always yield tool call complete event if there were tool calls
            if parsed_tool_calls:
                yield ProviderToolCallCompleteEvent(
                    tool_calls=parsed_tool_calls,
                    content=full_content if full_content else None
                )
            
        except Exception as e:
            yield ContentDeltaEvent(delta=f"\nError calling LLM: {str(e)}")
