# HTTP API Testing Guide

This guide explains how to test the nanobot HTTP API.

## 📋 Prerequisites

1. Install dependencies:
```bash
pip install fastapi uvicorn httpx rich
```

2. Make sure you have configured nanobot (API keys, etc.)

---

## 🧪 Running Tests

### Option 1: Mock Tests (No API Key Required)

These tests mock all external dependencies, so no real API key is needed:

```bash
pytest tests/test_http_api.py -v
```

### Option 2: Integration Tests (Requires Running Server)

First, start the nanobot server:

```bash
nanobot serve --port 8000
```

Then run the integration tests:

```bash
pytest tests/test_http_api.py -v -m integration
```

### Option 3: Interactive Test Script

For a more visual testing experience, use the interactive script:

```bash
# First start the server
nanobot serve --port 8000

# Then in another terminal
python tests/test_api_script.py
```

---

## 🔍 What the Tests Cover

### Mock Tests
- ✅ Health check endpoint
- ✅ Chat completions with missing messages (error case)
- ✅ Non-streaming chat completions
- ✅ Streaming chat completions (SSE format)

### Integration Tests
- ✅ Live health check
- ✅ Real non-streaming chat with the agent
- ✅ Real streaming chat with SSE parsing

---

## 📱 Testing with iLogAgent (iOS)

1. Start the nanobot server:
```bash
nanobot serve --port 8000
```

2. Configure iLogAgent:
   - Open `iLogAgent/iLogAgent/ModelConfig.plist`
   - Set `BaseURL` to `http://localhost:8000/v1/chat/completions`
   - (For real device, use your Mac's LAN IP instead of localhost)

3. Run iLogAgent in Xcode and start chatting!

---

## 🐛 Troubleshooting

### Server won't start
- Check if port 8000 is already in use
- Verify your `~/.nanobot/config.json` has valid API keys

### Tests fail to connect
- Make sure the server is running on the correct port
- Check firewall settings
- Verify `localhost` resolves correctly

### Streaming issues
- Check that the response has `content-type: text/event-stream`
- Verify SSE chunks are formatted correctly (`data: ` prefix)

---

## 📊 Example Output

### Successful test run:
```
============================================================
📊 Test Summary
   Health Check: ✅ PASSED
   Non-streaming Chat: ✅ PASSED
   Streaming Chat: ✅ PASSED

🎉 All tests passed! Your API is working correctly!
```
