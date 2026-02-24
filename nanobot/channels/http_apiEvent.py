"""HTTP API server for nanobot with real-time SSE streaming events."""

import asyncio
import json
import time
from typing import AsyncGenerator, Optional
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from loguru import logger

from nanobot.config.loader import load_config
from nanobot.bus.queue import MessageBus
from nanobot.providers.litellm_provider_streamEvent import LiteLLMProviderStreamEvent
from nanobot.agent.loop_streamEvent import AgentLoopStreamEvent
from nanobot.agent.stream_events import (
    StreamEvent,
    ContentDeltaEvent,
    ToolCallStartEvent,
    ToolCallEndEvent,
    IterationStartEvent,
    IterationEndEvent,
    DoneEvent,
)
from nanobot.agent.tools.execute_plan import ExecutePlanTool
from nanobot.agent.tools.create_plan import CreatePlanTool

# Pydantic models for OpenAI-compatible requests and responses
class Message(BaseModel):
    """OpenAI-compatible message."""
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="deepseek-chat")
    messages: list[Message]
    temperature: float = Field(default=0.7, ge=0, le=2)
    stream: bool = Field(default=False)
    max_tokens: Optional[int] = Field(default=None)


class ChatCompletionChoiceDelta(BaseModel):
    """OpenAI-compatible choice delta."""
    role: Optional[str] = None
    content: Optional[str] = None


class ChatCompletionChoice(BaseModel):
    index: int
    delta: ChatCompletionChoiceDelta
    finish_reason: Optional[str] = None


class ChatCompletionStreamResponse(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChoice]


# Global agent instance
_agent: Optional[AgentLoopStreamEvent] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage agent lifecycle."""
    global _agent

    logger.info("🚀 Starting nanobot HTTP API Event server...")

    config = load_config()

    api_key = config.get_api_key()
    api_base = config.get_api_base()
    model = config.agents.defaults.model
    is_bedrock = model.startswith("bedrock/")
    if not api_key and not is_bedrock:
        logger.error("No API key configured")
        raise RuntimeError("No API key configured")
    
    bus = MessageBus()
    provider = LiteLLMProviderStreamEvent(
        api_key=api_key,
        api_base=api_base,
        default_model=model
    )

    _agent = AgentLoopStreamEvent(
        bus=bus,
        provider=provider,
        workspace=config.workspace_path,
        model=model,
        max_iterations=config.agents.defaults.max_tool_iterations,
        brave_api_key=config.tools.web.search.api_key or None,
        exec_config=config.tools.exec,
        restrict_to_workspace=config.tools.restrict_to_workspace,
        use_history=False
    )

    # Register planning tools
    _agent.tools.register(CreatePlanTool(
        bus=bus,
        provider=provider,
        workspace=config.workspace_path,
        model=model,
        brave_api_key=config.tools.web.search.api_key or None,
        exec_config=config.tools.exec,
        restrict_to_workspace=config.tools.restrict_to_workspace,
        use_history=False
    ))
    
    _agent.tools.register(ExecutePlanTool(
        bus=bus,
        provider=provider,
        workspace=config.workspace_path,
        model=model,
        brave_api_key=config.tools.web.search.api_key or None,
        exec_config=config.tools.exec,
        restrict_to_workspace=config.tools.restrict_to_workspace,
        use_history=False
    ))
    logger.info(f"✅ Agent initialized with model: {model}")
    yield
    logger.info("👋 Shutting down nanobot HTTP API Event server...")


app = FastAPI(
    title="nanobot API Event",
    description="OpenAI-compatible real-time SSE streaming for nanobot agent",
    version="0.0.1",
    lifespan=lifespan
)


def _create_event_chunk(
    response_id: str,
    created_time: int,
    model: str,
    content: Optional[str] = None,
    role: Optional[str] = None,
    finish_reason: Optional[str] = None,
) -> str:
    """Create an SSE chunk in OpenAI format."""
    delta = ChatCompletionChoiceDelta()
    if role:
        delta.role = role
    if content:
        delta.content = content
    
    chunk = ChatCompletionStreamResponse(
        id=response_id,
        created=created_time,
        model=model,
        choices=[
            ChatCompletionChoice(
                index=0,
                delta=delta,
                finish_reason=finish_reason
            )
        ]
    )
    return f"data: {chunk.model_dump_json()}\n\n"


async def generate_stream_response(
    messages: list[Message],
    model: str
) -> AsyncGenerator[str, None]:
    """Generate real-time SSE stream compatible with OpenAI format."""
    global _agent
    if not _agent:
        raise RuntimeError("Agent not initialized")
    
    # Convert messages to nanobot format
    user_message = messages[-1].content if messages else ""
    session_id = f"api:{hash(str(messages))}"

    # Create SSE format chunks
    response_id = f"chatcmpl-{int(time.time())}"
    created_time = int(time.time())

    # Send first chunk with role
    yield _create_event_chunk(
        response_id=response_id,
        created_time=created_time,
        model=model,
        role="assistant"
    )

    # Process with real-time event stream
    try:
        logger.info("Starting to process events...")
        async for event in _agent.process_direct(
            content=user_message,
            session_key=session_id,
            channel="api",
            chat_id=session_id
        ):
            logger.info(f"Received event: {event.type}")
            if event.type == "content_delta":
                logger.info(f"Content delta: {repr(event.delta)}")
                yield _create_event_chunk(
                    response_id=response_id,
                    created_time=created_time,
                    model=model,
                    content=event.delta
                )
            
            elif event.type == "tool_call_start":
                logger.info(f"Tool call started: {event.tool_name}")
                tool_marker = f"\n\n🔧 [Tool: {event.tool_name}] Starting...\n"
                yield _create_event_chunk(
                    response_id=response_id,
                    created_time=created_time,
                    model=model,
                    content=tool_marker
                )
            
            elif event.type == "tool_call_end":
                logger.info(f"Tool call completed: {event.tool_name}")
                tool_end_marker = f"✅ [Tool: {event.tool_name}] Completed\n\n"
                yield _create_event_chunk(
                    response_id=response_id,
                    created_time=created_time,
                    model=model,
                    content=tool_end_marker
                )
            
            elif event.type == "iteration_start":
                logger.info(f"Iteration {event.iteration} started")
            
            elif event.type == "iteration_end":
                logger.info(f"Iteration {event.iteration} ended")
            
            elif event.type == "done":
                yield _create_event_chunk(
                    response_id=response_id,
                    created_time=created_time,
                    model=model,
                    finish_reason="stop"
                )
                yield "data: [DONE]\n\n"

    except Exception as e:
        logger.error(f"Error processing request: {e}")
        yield _create_event_chunk(
            response_id=response_id,
            created_time=created_time,
            model=model,
            content=f"\nError: {str(e)}"
        )
        yield _create_event_chunk(
            response_id=response_id,
            created_time=created_time,
            model=model,
            finish_reason="stop"
        )
        yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible chat completions endpoint."""
    if not request.messages:
        raise HTTPException(status_code=400, detail="Messages are required")

    if request.stream:
        return StreamingResponse(
            generate_stream_response(request.messages, request.model),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            }
        )
    else:
        global _agent
        if not _agent:
            raise HTTPException(status_code=500, detail="Agent not initialized")
        
        user_message = request.messages[-1].content
        session_id = f"api:{hash(str(request.messages))}"
        
        final_content = ""
        async for event in _agent.process_direct(
            content=user_message,
            session_key=session_id,
            channel="api",
            chat_id=session_id
        ):
            if isinstance(event, ContentDeltaEvent):
                final_content += event.delta
            elif isinstance(event, DoneEvent):
                final_content = event.final_content
        
        return {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": final_content
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0
            }
        }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "agent_initialized": _agent is not None}
