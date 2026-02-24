from nanobot.bus.events import Plan, Task
from nanobot.agent.tools.base import Tool
from loguru import logger
from nanobot.providers.litellm_provider_stream import LiteLLMProviderStream
from nanobot.config.prompts_template_zh import create_plan_system_prompt
from nanobot.agent.loop_stream import AgentLoopStream
import json
from typing import Any



class CreatePlanTool(Tool, AgentLoopStream):
    """Tool to create a plan for a user."""
    def __init__(self, 
        bus,
        provider: "LiteLLMProviderStream",
        workspace,
        model=None,
        max_iterations=20,
        brave_api_key=None,
        exec_config=None,
        cron_service=None,
        restrict_to_workspace=False,
        use_history=True):
        # Initialize the tool with the provided parameters for AgentLoopStream
        self.agent_loop = AgentLoopStream(
            bus, 
            provider, 
            workspace, 
            model, 
            max_iterations, 
            brave_api_key, 
            exec_config, 
            cron_service, 
            restrict_to_workspace,
            use_history
        )
    @property
    def name(self) -> str:
        return "create_plan"
    
    @property
    def description(self) -> str:
        return "Create a detailed task plan for complex requests. Use this for multi-step tasks."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The user's request that needs to be broken into tasks"
                }
            },
            "required": ["query"]
        }
    
    async def execute(self, query: str) -> str:
        global _active_plan
        from nanobot.agent.context import ContextBuilder
        context_builder = ContextBuilder(self.workspace)
        full_system_prompt = context_builder.build_system_prompt()
        planning_prompt = create_plan_system_prompt(full_system_prompt)
        messages = [
            {"role": "system", "content": planning_prompt},
            {"role": "user", "content": f"用户需求：{query}\n\n请生成任务规划。"}
        ]
        logger.info(f"Creating plan for query: {query}")
        # Maybe No need to use tools for this task
        response = await self.agent_loop.provider.chat_stream_v2(
            messages=messages,
            tools=None,
            model=self.model
        )
        try:
            plan_data = json.loads(response.content)
            tasks = [Task(**t) for t in plan_data["tasks"]]
            _active_plan = Plan(tasks=tasks, original_query=query, overall_goal=plan_data["overall_goal"])
            
            plan_summary = f"✅ 规划创建成功！\n\n📋 总体目标：{_active_plan.overall_goal}\n\n📝 任务列表：\n"
            for i, task in enumerate(_active_plan.tasks, 1):
                dep_str = f" (依赖: {', '.join(task.dependencies)})" if task.dependencies else ""
                plan_summary += f"  {i}. {task.description}{dep_str}\n"
            
            plan_summary += "\n请使用 execute_plan 工具来执行这个规划。"
            logger.info(f"Plan created with {len(tasks)} tasks")
            return plan_summary

        except Exception as e:
            error_msg = f"❌ 规划创建失败：{e}\n\n响应内容：{response.content}"
            logger.error(error_msg)
            return error_msg
        
        