# Nanobot 实时流式响应系统使用说明

### 2026-02-24

原始README.md文件参考 [ORIGINAL_README.md](ORIGINAL_README.md)。

## 概述

这是一个增强版的 ReAct 框架，支持实时流式返回，包括：
- 大模型输出的实时流式显示
- 工具调用的实时通知
- 迭代过程的跟踪

## 文件结构

### 新增的核心文件

| 文件 | 说明 |
|------|------|
| `nanobot/agent/stream_events.py` | 事件定义模块 |
| `nanobot/providers/litellm_provider_streamEvent.py` | 支持事件流的 Provider |
| `nanobot/agent/loop_streamEvent.py` | 支持事件流的 Agent Loop |
| `nanobot/channels/http_apiEvent.py` | 支持事件流的 API 服务 |

### 启动和测试文件

| 文件 | 说明 |
|------|------|
| `start_api_event.py` | API 服务启动脚本（端口 8001） |
| `advanced_client.py` | 高级交互式客户端 |
| `test_stream_event.py` | 简单测试脚本 |

## 快速开始

### 0. 初始化 nanobot

在使用实时流式响应系统之前，您需要先安装和初始化 nanobot：

**安装 nanobot**

```bash
# 从源码安装（推荐用于开发）
cd nanobot
pip install -e .

# 或从 PyPI 安装（稳定版本）
pip install nanobot-ai
```

**初始化配置**

```bash
nanobot onboard
```

**配置 API 密钥**

编辑 `~/.nanobot/config.json` 文件，添加您的 API 密钥：

```json
{
  "providers": {
    "openrouter": {
      "apiKey": "sk-or-v1-xxx"
    }
  },
  "agents": {
    "defaults": {
      "model": "anthropic/claude-opus-4-5"
    }
  }
}
```

> [!TIP]
> 获取 API 密钥：[OpenRouter](https://openrouter.ai/keys) (LLM)
> 您也可以将模型更改为 `minimax/minimax-m2` 以降低成本。

**安装额外依赖**

实时流式响应系统需要以下额外依赖：

```bash
pip install rich httpx
```

这些依赖在安装 nanobot 时应该已经被自动安装，但如果遇到问题，可以手动执行上述命令。

### 1. 启动 API 服务

```bash
python start_api_event.py
```

服务将在 `http://localhost:8001` 启动。

### 2. 运行高级客户端

```bash
python advanced_client.py
```

这会启动一个交互式聊天界面。

### 3. 使用 OpenAI SDK 调用

你也可以使用标准的 OpenAI SDK 来调用：

```python
from openai import AsyncOpenAI

client = AsyncOpenAI(
    base_url="http://localhost:8001/v1",
    api_key="dummy"
)

stream = await client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "user", "content": "列出当前目录文件"}
    ],
    stream=True
)

async for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

## 架构说明

### 事件流架构

```
客户端 (OpenAI SDK / advanced_client.py)
    ↓ SSE 连接
http_apiEvent.py (消费事件 → 转 OpenAI 格式 SSE)
    ↓
loop_streamEvent.py (ReAct 循环 → 产出事件流)
    ↓
litellm_provider_streamEvent.py (LLM 调用 → 产出内容/工具调用事件)
```

### 事件类型

| 事件类型 | 说明 |
|---------|------|
| `ContentDeltaEvent` | LLM 文本输出增量 |
| `ToolCallStartEvent` | 工具调用开始 |
| `ToolCallEndEvent` | 工具调用结束 |
| `IterationStartEvent` | 新一轮迭代开始 |
| `IterationEndEvent` | 迭代结束 |
| `DoneEvent` | 整个流程完成 |
| `ProviderToolCallCompleteEvent` | Provider 内部工具调用完成 |

## 客户端特性

### advanced_client.py

- ✅ 实时显示 LLM 输出
- ✅ 工具调用通知（带图标）
- ✅ 美观的 UI（使用 Rich 库）
- ✅ 交互式聊天模式
- ✅ 退出命令（quit/exit/q）

### 显示示例

```
┌─────────────────────────────────────────┐
│ 👤 User: 列出当前目录文件                  │
└─────────────────────────────────────────┘
🤖 Assistant is thinking... ⠋
┌─────────────────────────────────────────┐
│ 🔧 Executing tool: filesystem            │
└─────────────────────────────────────────┘
┌─────────────────────────────────────────┐
│ ✅ Tool execution completed              │
└─────────────────────────────────────────┘
┌─────────────────────────────────────────┐
│ 🤖 Assistant: 当前目录包含以下文件...       │
└─────────────────────────────────────────┘
✅ Response complete!
```

## 向后兼容性

- 原有的 `loop_stream.py`、`http_api.py` 等文件完全保留
- 新 API 完全兼容 OpenAI 格式
- 可以同时运行新旧服务（建议使用不同端口）

## 扩展建议

### 1. 在客户端显示工具调用详情

修改 `http_apiEvent.py`，在工具调用时发送更多信息：

```python
# 在 ToolCallStartEvent 时
tool_info = json.dumps(event.tool_arguments, ensure_ascii=False)
tool_marker = f"\n\n🔧 [Tool: {event.tool_name}]\nArguments: {tool_info}\n"
```

### 2. 使用 WebSocket 替代 SSE

如果需要双向通信，可以考虑使用 WebSocket。

### 3. 添加进度指示器

对于长时间运行的工具，可以添加进度更新事件。

## 故障排除

### 端口被占用

修改 `start_api_event.py` 中的端口号：

```python
uvicorn.run(
    "nanobot.channels.http_apiEvent:app",
    host="0.0.0.0",
    port=8002,  # 改为其他端口
    reload=True
)
```

### 依赖缺失

确保安装了所需依赖：

```bash
pip install rich httpx
```

## 总结

这个重构实现了：
1. ✅ 真正的实时流式返回
2. ✅ 工具调用信息实时通知
3. ✅ 完整的事件流架构
4. ✅ 向后兼容 OpenAI API
5. ✅ 美观的客户端 UI
