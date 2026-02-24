"""Agent loop with streaming support."""

import json
from pathlib import Path
from typing import Any

from loguru import logger

from nanobot.agent.loop import AgentLoop
from nanobot.bus.events import InboundMessage, OutboundMessage


class AgentLoopStream(AgentLoop):
    """
    Agent loop with streaming support.
    
    Extends AgentLoop to stream LLM responses.
    Added a use_history parameter to control whether to include history in the LLM call.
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
    ) -> None:
        """
        Process a message directly with streaming output.
        
        Args:
            content: The message content.
            session_key: Session identifier.
            channel: Source channel (for context).
            chat_id: Source chat ID (for context).
        """
        msg = InboundMessage(
            channel=channel,
            sender_id="user",
            chat_id=chat_id,
            content=content
        )
        
        response = await self._process_message(msg, system_prompt)
        return response.content if response else ""
    
    async def _process_message(self, msg: InboundMessage, system_prompt: str | None = None) -> OutboundMessage | None:
        """
        Process a single inbound message with streaming.
        
        Args:
            msg: The inbound message to process.
            system_prompt: Optional system prompt for the LLM.
        
        Returns:
            The response message, or None if no response needed.
        """
        from nanobot.providers.litellm_provider_stream import LiteLLMProviderStream
        
        if msg.channel == "system":
            return await self._process_system_message(msg)
        
        logger.info(f"SHIT! Processing message from {msg.channel}:{msg.sender_id}")
        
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
        
        # Temporary: Do not include history in the our alpha version
        messages = self.context.build_messages(
            history=session.get_history(),
            current_message=msg.content,
            media=msg.media if msg.media else None,
            channel=msg.channel,
            chat_id=msg.chat_id,
            system_prompt=system_prompt,
            use_history=False
        )
        
        iteration = 0
        final_content = None
        
        while iteration < self.max_iterations:
            iteration += 1
            if isinstance(self.provider, LiteLLMProviderStream):
                logger.info(f"Iteration {iteration} with LiteLLMProviderStream")
                response = await self.provider.chat_stream_v2(
                    messages=messages,
                    tools=self.tools.get_definitions(),
                    model=self.model
                )                
                if response.has_tool_calls:
                    tool_call_dicts = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments)
                            }
                        }
                        for tc in response.tool_calls
                    ]
                    messages = self.context.add_assistant_message(
                        messages, response.content, tool_call_dicts
                    )
                    
                    for tool_call in response.tool_calls:
                        args_str = json.dumps(tool_call.arguments)
                        logger.debug(f"Executing tool: {tool_call.name} with arguments: {args_str}")
                        result = await self.tools.execute(tool_call.name, tool_call.arguments)
                        messages = self.context.add_tool_result(
                            messages, tool_call.id, tool_call.name, result
                        )
                else:
                    final_content = response.content
                    print("\n🤖 Assistant: ", end="", flush=True)
                    async for chunk in self.provider.chat_stream(
                        messages=messages,
                        tools=self.tools.get_definitions(),
                        model=self.model
                    ):
                        print(chunk, end="", flush=True)
                        if final_content is None:
                            final_content = ""
                        final_content += chunk
                    print()
                    break

        if final_content is None:
            final_content = "I've completed processing but have no response to give."
        
        session.add_message("user", msg.content)
        session.add_message("assistant", final_content)
        
        try:
            self.sessions.save(session)
        except Exception as e:
            logger.warning(f"Failed to save session: {e}")
        
        return OutboundMessage(
            channel=msg.channel,
            chat_id=msg.chat_id,
            content=final_content
        )
