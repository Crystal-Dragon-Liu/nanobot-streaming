"""Debug script to check streaming response."""

import httpx
import json

async def test_stream():
    print("🔍 Testing streaming response...")
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        async with client.stream(
            "POST",
            "http://localhost:8000/v1/chat/completions",
            json={
                "model": "nanobot",
                "messages": [
                    {"role": "user", "content": "Say 'Hello, World!'"}
                ],
                "stream": True
            }
        ) as response:
            print(f"✅ Response status: {response.status_code}")
            print(f"✅ Content-Type: {response.headers.get('content-type')}")
            print("\n📦 Raw response chunks:")
            
            chunks_received = 0
            async for line in response.aiter_lines():
                chunks_received += 1
                print(f"  [{chunks_received}] {repr(line)}")
                
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        print("\n✅ Stream completed with [DONE]")
                        break
                    
                    try:
                        data = json.loads(data_str)
                        print(f"     → Parsed: {json.dumps(data, indent=6)}")
                    except json.JSONDecodeError as e:
                        print(f"     → JSON decode error: {e}")

if __name__ == "__main__":
    import asyncio
    asyncio.run(test_stream())
