"""Tests for nanobot HTTP API."""

import pytest
import json
from unittest.mock import AsyncMock, MagicMock, patch


# ============================================================================
# Mock Tests (no real API key needed)
# ============================================================================

@pytest.fixture
def app_with_mocks():
    """Create app with mocked dependencies."""
    with patch("nanobot.channels.http_api.load_config") as mock_load_config, \
         patch("nanobot.channels.http_api.MessageBus") as mock_bus, \
         patch("nanobot.channels.http_api.LiteLLMProviderStream") as mock_provider, \
         patch("nanobot.channels.http_api.AgentLoopStream") as mock_agent_loop, \
         patch("nanobot.channels.http_api.CreatePlanTool") as mock_create_plan, \
         patch("nanobot.channels.http_api.ExecutePlanTool") as mock_execute_plan:
        
        # Setup mocks
        mock_config = MagicMock()
        mock_config.get_api_key.return_value = "test-key"
        mock_config.get_api_base.return_value = None
        mock_config.agents.defaults.model = "test-model"
        mock_config.agents.defaults.max_tool_iterations = 20
        mock_config.workspace_path = "/tmp/test-workspace"
        mock_config.tools.web.search.api_key = None
        mock_config.tools.exec = MagicMock()
        mock_config.tools.restrict_to_workspace = False
        
        mock_load_config.return_value = mock_config
        
        mock_agent_instance = mock_agent_loop.return_value
        mock_agent_instance.process_direct = AsyncMock(return_value="Hello, I'm nanobot!")
        mock_agent_instance.tools = MagicMock()
        mock_agent_instance.tools.register = MagicMock()
        
        # Import here after patching and set the global _agent
        from nanobot.channels import http_api
        http_api._agent = mock_agent_instance
        
        from nanobot.channels.http_api import app
        
        yield app


def test_health_endpoint(app_with_mocks):
    """Test health check endpoint."""
    from fastapi.testclient import TestClient
    client = TestClient(app_with_mocks)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] == "ok"


def test_chat_completions_missing_messages(app_with_mocks):
    """Test chat completions with missing messages."""
    from fastapi.testclient import TestClient
    client = TestClient(app_with_mocks)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [],
            "stream": False
        }
    )
    assert response.status_code == 400
    data = response.json()
    assert "detail" in data
    assert "Messages are required" in data["detail"]


def test_chat_completions_non_streaming(app_with_mocks):
    """Test non-streaming chat completions."""
    from fastapi.testclient import TestClient
    client = TestClient(app_with_mocks)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Hello!"}
            ],
            "stream": False
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "id" in data
    assert "object" in data
    assert data["object"] == "chat.completion"
    assert "choices" in data
    assert len(data["choices"]) > 0
    assert "message" in data["choices"][0]


def test_chat_completions_streaming(app_with_mocks):
    """Test streaming chat completions."""
    from fastapi.testclient import TestClient
    client = TestClient(app_with_mocks)
    
    # Use stream=True (TestClient doesn't take stream parameter)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Hello!"}
            ],
            "stream": True
        }
    )
    
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    
    # Check that we get SSE chunks
    content = response.content.decode("utf-8")
    assert "data:" in content or "[DONE]" in content


# ============================================================================
# Integration Tests (requires real configuration - skip by default)
# ============================================================================

@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skip(reason="Requires nanobot serve to be running. Use -m integration to run.")
async def test_api_live():
    """
    Live integration test - requires nanobot serve to be running.
    
    To run:
        1. Start server: nanobot serve --port 8000
        2. Run test: pytest tests/test_http_api.py -m integration
    """
    import httpx
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        # Test health endpoint
        health_response = await client.get("http://localhost:8000/health")
        assert health_response.status_code == 200
        health_data = health_response.json()
        assert health_data["status"] == "ok"
        print(f"✅ Health check passed: {health_data}")
        
        # Test non-streaming chat
        chat_response = await client.post(
            "http://localhost:8000/v1/chat/completions",
            json={
                "model": "nanobot",
                "messages": [
                    {"role": "user", "content": "Hello, please introduce yourself in one sentence."}
                ],
                "stream": False
            }
        )
        assert chat_response.status_code == 200
        chat_data = chat_response.json()
        assert "choices" in chat_data
        assert len(chat_data["choices"]) > 0
        response_content = chat_data["choices"][0]["message"]["content"]
        print(f"✅ Non-streaming response: {response_content[:100]}...")
        
        # Test streaming chat
        print("\n🔄 Testing streaming response...")
        async with client.stream(
            "POST",
            "http://localhost:8000/v1/chat/completions",
            json={
                "model": "nanobot",
                "messages": [
                    {"role": "user", "content": "Say hello!"}
                ],
                "stream": True
            }
        ) as stream_response:
            assert stream_response.status_code == 200
            chunks_received = 0
            full_content = ""
            
            async for line in stream_response.aiter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        print("✅ Stream completed with [DONE]")
                        break
                    
                    try:
                        data = json.loads(data_str)
                        chunks_received += 1
                        
                        if "choices" in data and len(data["choices"]) > 0:
                            delta = data["choices"][0]["delta"]
                            if "content" in delta and delta["content"]:
                                full_content += delta["content"]
                                print(delta["content"], end="", flush=True)
                    
                    except json.JSONDecodeError:
                        pass
            
            print(f"\n✅ Received {chunks_received} chunks")
            print(f"✅ Full content: {full_content[:100]}...")
            assert chunks_received > 0
            assert len(full_content) > 0


if __name__ == "__main__":
    # Run the mock tests
    pytest.main([__file__, "-v"])
