from nanobot.bus.events import Plan, Task, TaskStatus
from nanobot.agent.tools.base import Tool
from loguru import logger
from nanobot.providers.litellm_provider_stream import LiteLLMProviderStream
from nanobot.config.prompts_template_zh import create_execute_plan_prompt
from nanobot.agent.loop_stream import AgentLoopStream
import json
from typing import Any

class ExecutePlanTool(Tool):
    """Tool to execute a plan for a user."""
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
        return "execute_plan"
    
    @property
    def description(self) -> str:
        return "Execute the plan that was previously created by create_plan."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {},
            "required": []
        }

    async def execute(self) -> str:
        global _active_plan
        if not _active_plan:
            return "❌ 没有活跃的规划，请先调用 create_plan"
        
        plan = _active_plan
        completed_tasks: list[Task] = []

        logger.info(f"Executing plan for query: {plan.overall_goal}")
        print(f"\n🚀 开始执行规划：{plan.overall_goal}\n")
        while any(t.status == TaskStatus.PENDING for t in plan.tasks):
            for task in plan.tasks:
                if task.status == TaskStatus.PENDING:
                    deps_ok = all(
                        dep in [t.id for t in completed_tasks] 
                        for dep in task.dependencies
                    )
                    if deps_ok:
                        task.status = TaskStatus.COMPLETED
                        print(f"📋 执行任务 {task.id}: {task.description}")
                        try:
                            result = await self._execute_single_task(
                                task,
                                plan,
                                completed_tasks
                            )
                            task.result = result
                            task.status = TaskStatus.COMPLETED
                            completed_tasks.append(task)
                            print(f"✅ 任务 {task.id} 完成\n")
                        except Exception as e:
                            task.error = str(e)
                            task.status = TaskStatus.FAILED
                            print(f"❌ 任务 {task.id} 失败：{e}\n")
                            logger.error(f"Task {task.id} failed: {e}")

        success_count = sum(1 for t in plan.tasks if t.status == TaskStatus.COMPLETED)
        summary = f"\n📊 执行完成！\n\n成功：{success_count}/{len(plan.tasks)}\n\n"

        for task in plan.tasks:
            status_emoji = "✅" if task.status == TaskStatus.COMPLETED else "❌"
            summary += f"{status_emoji} {task.description}\n"
            if task.result:
                summary += f"   结果：{task.result[:200]}...\n"
            if task.error:
                summary += f"   错误：{task.error}\n"
        
        _active_plan = None
        logger.info(f"Plan execution completed: {success_count}/{len(plan.tasks)} succeeded")
        return summary

    
    async def _execute_single_task(self, 
        task: Task,
        plan: Plan,
        completed_tasks: list[Task]
    ) -> str:
        """Execute a single task in the plan."""
        completed_summary = "\n".join([
            f"- {t.description}: {t.result[:100] if t.result else '已完成'}"
            for t in completed_tasks
        ])
        task_system_prompt = create_execute_plan_prompt(
            overall_goal=plan.overall_goal,
            description=task.description,
            completed_summary=completed_summary
        )

        result = await self.agent_loop.process_direct(
            content= task.description,
            session_key=f"task:{task.id}",
            system_prompt=task_system_prompt
        )
        return result or "任务完成"

