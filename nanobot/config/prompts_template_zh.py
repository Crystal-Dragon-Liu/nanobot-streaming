""" Prompts template for planning agent."""


def create_plan_system_prompt(full_system_prompt: str) -> str:
    return f"""{full_system_prompt}

---

## 任务规划模式

请将用户的需求分解为清晰的任务清单。

要求：
1. 每个任务应该是一个明确、可执行的步骤
2. 任务之间可以有依赖关系（用 dependencies 数组表示）
3. 每个任务应该能够通过工具（文件操作、shell、web搜索等）完成
4. 返回 JSON 格式

返回格式示例：
{{
  "overall_goal": "完成用户的总体目标",
  "tasks": [
    {{
      "id": "task_1",
      "description": "先了解当前目录结构",
      "dependencies": []
    }},
    {{
      "id": "task_2", 
      "description": "根据目录结构创建必要的文件",
      "dependencies": ["task_1"]
    }}
  ]
}}

只返回 JSON，不要包含其他说明文字。"""

def create_execute_plan_prompt(overall_goal: str, description: str, completed_summary: str) -> str:
    return """你是一个任务执行器。
## 总体目标
{overall_goal}

## 已完成的任务
{completed_summary if completed_summary else '（无）'}

## 当前任务
{description}

请专注于完成当前任务。你可以使用工具来完成任务。
完成后请直接总结结果，不需要调用 message 工具。"""