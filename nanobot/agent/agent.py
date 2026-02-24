"""Planning Agent: A planning agent that plans and executes tasks."""


from typing import Callable
from nanobot.agent.loop_stream import AgentLoopStream
from nanobot.providers.litellm_provider_stream import LiteLLMProviderStream
from nanobot.bus.events import Plan, Task, TaskStatus

class PlanningAgent:
    """Planning Agent: A planning agent that plans and executes tasks."""

    def __init__(self, 
        provider: LiteLLMProviderStream, 
        task_executor_factory: Callable[[], AgentLoopStream]
    ):
        self.provider = provider
        self.task_executor_factory = task_executor_factory

        
    async def create_plan(self, query: str) -> Plan:
        """Create a plan for the given query."""
        pass