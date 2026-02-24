"""HTTP API server for nanobot with OpenAI-compatible SSE streaming."""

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
from nanobot.providers.litellm_provider_stream import LiteLLMProviderStream
from nanobot.agent.loop_stream import AgentLoopStream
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
_agent: Optional[AgentLoopStream] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage agent lifecycle."""
    global _agent

    logger.info("🚀 Starting nanobot HTTP API server...")

    config = load_config()

    api_key = config.get_api_key()
    api_base = config.get_api_base()
    model = config.agents.defaults.model
    is_bedrock = model.startswith("bedrock/")
    if not api_key and not is_bedrock:
        logger.error("No API key configured")
        raise RuntimeError("No API key configured")
    
    bus = MessageBus()
    provider = LiteLLMProviderStream(
        api_key=api_key,
        api_base=api_base,
        default_model=model
    )

    _agent = AgentLoopStream(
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
    # 交出控制权，应用开始运行
    yield
    logger.info("👋 Shutting down nanobot HTTP API server...")

app = FastAPI(
    title = "nanobot API",
    description = "OpenAI-compatible SSE streaming for nanobot agent",
    version="0.0.1",
    lifespan=lifespan
)

async def generate_stream_response(
    messages: list[Message],
    model: str
) -> AsyncGenerator[str, None]:
    """Generate SSE stream compatible with OpenAI format."""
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
    first_chunk = ChatCompletionStreamResponse(
        id=response_id,
        created=created_time,
        model=model,
        choices=[
            ChatCompletionChoice(
                index=0,
                delta=ChatCompletionChoiceDelta(role="assistant"),
                finish_reason=None
            )
        ]
    )
    yield f"data: {first_chunk.model_dump_json()}\n\n"

    # Get response from agent
    try:
        response = await _agent.process_direct(
            content=user_message,
            session_key=session_id,
            channel="api",
            chat_id=session_id
        )
        # Stream the response in chunks (not single characters)
        chunk_size = 3  # Send 3 characters at a time for smoother streaming
        for i in range(0, len(response), chunk_size):
            chunk_content = response[i:i+chunk_size]
            chunk = ChatCompletionStreamResponse(
                id=response_id,
                created=created_time,
                model=model,
                choices=[
                    ChatCompletionChoice(
                        index=0,
                        delta=ChatCompletionChoiceDelta(content=chunk_content),
                        finish_reason=None
                    )
                ]
            )
            yield f"data: {chunk.model_dump_json()}\n\n"
            await asyncio.sleep(0.03)  # Slightly longer delay for smoother feel

    except Exception as e:
        logger.error(f"Error processing request: {e}")
        error_chunk = ChatCompletionStreamResponse(
            id=response_id,
            created=created_time,
            model=model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    delta=ChatCompletionChoiceDelta(content=f"\nError: {str(e)}"),
                    finish_reason=None
                )
            ]
        )
        yield f"data: {error_chunk.model_dump_json()}\n\n"
    
    # Send final chunk
    final_chunk = ChatCompletionStreamResponse(
        id=response_id,
        created=created_time,
        model=model,
        choices=[
            ChatCompletionChoice(
                index=0,
                delta=ChatCompletionChoiceDelta(),
                finish_reason="stop"
            )
        ]
    )
    yield f"data: {final_chunk.model_dump_json()}\n\n"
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
        # Non-streaming mode (for completeness)
        global _agent
        if not _agent:
            raise HTTPException(status_code=500, detail="Agent not initialized")
        
        user_message = request.messages[-1].content
        session_id = f"api:{hash(str(request.messages))}"
        response = await _agent.process_direct(
            content=user_message,
            session_key=session_id,
            channel="api",
            chat_id=session_id
        )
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
                        "content": response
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