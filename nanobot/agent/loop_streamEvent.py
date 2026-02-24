"""Agent loop with streaming event support."""

import json
from pathlib import Path
from typing import Any, AsyncGenerator

from loguru import logger

from nanobot.agent.loop import AgentLoop
from nanobot.bus.events import InboundMessage, OutboundMessage
from nanobot.agent.stream_events import (
    StreamEvent,
    ContentDeltaEvent,
    ToolCallStartEvent,
    ToolCallEndEvent,
    IterationStartEvent,
    IterationEndEvent,
    DoneEvent,
    ProviderToolCallCompleteEvent,
)


class AgentLoopStreamEvent(AgentLoop):
    """
    Agent loop with streaming event support.
    
    Extends AgentLoop to stream events including LLM responses and tool calls.
    """
    
    def __init__(
        self,
        bus,
        provider,
        workspace,
        model=None,
        max_iterations=20,
        brave_api_key=None,
        exec_config=None,
        cron_service=None,
        restrict_to_workspace=False,
        use_history=True,
    ):
        super().__init__(
            bus=bus,
            provider=provider,
            workspace=workspace,
            model=model,
            max_iterations=max_iterations,
            brave_api_key=brave_api_key,
            exec_config=exec_config,
            cron_service=cron_service,
            restrict_to_workspace=restrict_to_workspace,
        )
        self.use_history = use_history
    
    async def process_direct(
        self,
        content: str,
        session_key: str = "cli:direct",
        channel: str = "cli",
        chat_id: str = "direct",
        system_prompt: str | None = None
    ) -> AsyncGenerator[StreamEvent, None]:
        """
        Process a message directly with streaming event output.
        
        Args:
            content: The message content.
            session_key: Session identifier.
            channel: Source channel (for context).
            chat_id: Source chat ID (for context).
            system_prompt: Optional system prompt.
        
        Yields:
            StreamEvent objects as they are generated.
        """
        msg = InboundMessage(
            channel=channel,
            sender_id="user",
            chat_id=chat_id,
            content=content
        )
        
        final_content = ""
        async for event in self._process_message_stream(msg, system_prompt):
            yield event
            if isinstance(event, ContentDeltaEvent):
                final_content += event.delta
            elif isinstance(event, DoneEvent):
                final_content = event.final_content
        
        # Save session
        session = self.sessions.get_or_create(msg.session_key)
        session.add_message("user", msg.content)
        session.add_message("assistant", final_content)
        
        try:
            self.sessions.save(session)
        except Exception as e:
            logger.warning(f"Failed to save session: {e}")
    
    async def _process_message_stream(
        self, 
        msg: InboundMessage, 
        system_prompt: str | None = None
    ) -> AsyncGenerator[StreamEvent, None]:
        """
        Process a single inbound message with streaming events.
        
        Args:
            msg: The inbound message to process.
            system_prompt: Optional system prompt for the LLM.
        
        Yields:
            StreamEvent objects.
        """
        from nanobot.providers.litellm_provider_streamEvent import LiteLLMProviderStreamEvent
        
        if msg.channel == "system":
            # For system messages, just yield done
            yield DoneEvent(final_content="")
            return
        
        logger.info(f"Processing message from {msg.channel}:{msg.sender_id}")
        
        session = self.sessions.get_or_create(msg.session_key)
        
        message_tool = self.tools.get("message")
        if hasattr(message_tool, "set_context"):
            message_tool.set_context(msg.channel, msg.chat_id)
        
        spawn_tool = self.tools.get("spawn")
        if hasattr(spawn_tool, "set_context"):
            spawn_tool.set_context(msg.channel, msg.chat_id)
        
        cron_tool = self.tools.get("cron")
        if hasattr(cron_tool, "set_context"):
            cron_tool.set_context(msg.channel, msg.chat_id)
        
        # Build messages
        messages = self.context.build_messages(
            history=session.get_history(),
            current_message=msg.content,
            media=msg.media if msg.media else None,
            channel=msg.channel,
            chat_id=msg.chat_id,
            system_prompt=system_prompt,
            use_history=self.use_history
        )
        
        iteration = 0
        final_content = ""
        has_more_work = True
        
        while iteration < self.max_iterations and has_more_work:
            iteration += 1
            yield IterationStartEvent(iteration=iteration)
            
            has_more_work = False
            
            if isinstance(self.provider, LiteLLMProviderStreamEvent):
                logger.info(f"Iteration {iteration} with LiteLLMProviderStreamEvent")
                
                async for event in self.provider.chat_stream_events(
                    messages=messages,
                    tools=self.tools.get_definitions(),
                    model=self.model
                ):
                    if event.type == "content_delta":
                        yield event
                        final_content += event.delta
                    
                    elif event.type == "provider_tool_call_complete":
                        # Handle tool calls
                        has_more_work = True
                        
                        # Add assistant message to context
                        tool_call_dicts = [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments)
                                }
                            }
                            for tc in event.tool_calls
                        ]
                        messages = self.context.add_assistant_message(
                            messages, event.content, tool_call_dicts
                        )
                        
                        # Execute each tool call
                        for tool_call in event.tool_calls:
                            args_str = json.dumps(tool_call.arguments)
                            logger.debug(f"Executing tool: {tool_call.name} with arguments: {args_str}")
                            
                            yield ToolCallStartEvent(
                                tool_name=tool_call.name,
                                tool_arguments=tool_call.arguments
                            )
                            
                            result = await self.tools.execute(tool_call.name, tool_call.arguments)
                            
                            yield ToolCallEndEvent(
                                tool_name=tool_call.name,
                                tool_result=result
                            )
                            
                            messages = self.context.add_tool_result(
                                messages, tool_call.id, tool_call.name, result
                            )
            
            yield IterationEndEvent(iteration=iteration)
        
        yield DoneEvent(final_content=final_content)
