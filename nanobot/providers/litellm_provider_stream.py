"""LiteLLM provider with streaming support."""

import os
from typing import Any, AsyncGenerator

import litellm
from litellm import acompletion

from nanobot.providers.litellm_provider import LiteLLMProvider
from nanobot.providers.base import LLMResponse, ToolCallRequest


class LiteLLMProviderStream(LiteLLMProvider):
    """
    LLM provider using LiteLLM with streaming support.
    
    Extends LiteLLMProvider to add streaming capabilities.
    """
    
    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> AsyncGenerator[str, None]:
        """
        Send a chat completion request with streaming.
        
        Args:
            messages: List of message dicts with 'role' and 'content'.
            tools: Optional list of tool definitions.
            model: Model identifier (e.g., 'anthropic/claude-sonnet-4-5').
            max_tokens: Maximum tokens in response.
            temperature: Sampling temperature.
        
        Yields:
            Chunks of response content as they arrive.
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
            response = await acompletion(**kwargs)
            async for chunk in response:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            yield f"\nError calling LLM: {str(e)}"
    
    async def chat_stream_v2(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        print_stream: bool = True,
    ) -> LLMResponse:
        """
        Send a chat completion request with streaming, returns LLMResponse.
        
        Args:
            messages: List of message dicts with 'role' and 'content'.
            tools: Optional list of tool definitions.
            model: Model identifier (e.g., 'anthropic/claude-sonnet-4-5').
            max_tokens: Maximum tokens in response.
            temperature: Sampling temperature.
            print_stream: Whether to print the streaming output.
        
        Returns:
            LLMResponse with content and/or tool calls.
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
            usage = {}
            
            response = await acompletion(**kwargs)
            async for chunk in response:
                if hasattr(chunk, "usage") and chunk.usage:
                    usage = {
                        "prompt_tokens": chunk.usage.prompt_tokens if hasattr(chunk.usage, "prompt_tokens") else 0,
                        "completion_tokens": chunk.usage.completion_tokens if hasattr(chunk.usage, "completion_tokens") else 0,
                        "total_tokens": chunk.usage.total_tokens if hasattr(chunk.usage, "total_tokens") else 0,
                    }
                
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
            
            parsed_tool_calls = []
            for tc in tool_calls:
                if tc["name"]:
                    try:
                        args = tc["arguments"]
                        if isinstance(args, str) and args:
                            import json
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
            
            return LLMResponse(
                content=full_content if full_content else None,
                tool_calls=parsed_tool_calls,
                finish_reason=finish_reason,
                usage=usage,
            )
            
        except Exception as e:
            return LLMResponse(
                content=f"Error calling LLM: {str(e)}",
                finish_reason="error",
            )
