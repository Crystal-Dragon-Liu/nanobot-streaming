#!/usr/bin/env python3
"""
Simple script to test the nanobot HTTP API.

Usage:
    1. Start the server: nanobot serve --port 8000
    2. Run this script: python tests/test_api_script.py
"""

import asyncio
import json
import httpx
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.status import Status

console = Console()


async def test_health_endpoint(base_url: str = "http://localhost:8000"):
    """Test the health check endpoint."""
    console.print("\n[bold blue]🔍 Testing health endpoint...[/bold blue]")
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.get(f"{base_url}/health")
            response.raise_for_status()
            data = response.json()
            
            console.print(f"[green]✅ Health check passed![/green]")
            console.print(f"   Status: {data['status']}")
            console.print(f"   Agent initialized: {data['agent_initialized']}")
            return True
        except Exception as e:
            console.print(f"[red]❌ Health check failed: {e}[/red]")
            console.print("[yellow]   Make sure the server is running with: nanobot serve --port 8000[/yellow]")
            return False


async def test_non_streaming_chat(base_url: str = "http://localhost:8000"):
    """Test non-streaming chat completion."""
    console.print("\n[bold blue]💬 Testing non-streaming chat...[/bold blue]")
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            response = await client.post(
                f"{base_url}/v1/chat/completions",
                json={
                    "model": "nanobot",
                    "messages": [
                        {"role": "user", "content": "Hello! Please introduce yourself briefly."}
                    ],
                    "stream": False,
                    "temperature": 0.7
                }
            )
            response.raise_for_status()
            data = response.json()
            
            content = data["choices"][0]["message"]["content"]
            console.print(Panel(
                Markdown(content),
                title="[green]🤖 Non-streaming Response[/green]",
                border_style="green"
            ))
            return True
        except Exception as e:
            console.print(f"[red]❌ Non-streaming chat failed: {e}[/red]")
            return False


async def test_streaming_chat(base_url: str = "http://localhost:8000"):
    """Test streaming chat completion."""
    console.print("\n[bold blue]🌊 Testing streaming chat...[/bold blue]")
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            console.print("[dim]Receiving stream...[/dim]\n")
            
            full_content = ""
            chunks_received = 0
            
            async with client.stream(
                "POST",
                f"{base_url}/v1/chat/completions",
                json={
                    "model": "nanobot",
                    "messages": [
                        {"role": "user", "content": "Tell me a short story about a robot learning to paint."}
                    ],
                    "stream": True,
                    "temperature": 0.8
                }
            ) as response:
                response.raise_for_status()
                
                console.print("[bold cyan]🤖 Agent is responding...[/bold cyan]\n")
                
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data_str = line[6:]
                        
                        if data_str == "[DONE]":
                            break
                        
                        try:
                            data = json.loads(data_str)
                            chunks_received += 1
                            
                            if "choices" in data and len(data["choices"]) > 0:
                                delta = data["choices"][0]["delta"]
                                if "content" in delta and delta["content"]:
                                    full_content += delta["content"]
                                    console.print(delta["content"], end="", style="cyan")
                        
                        except json.JSONDecodeError:
                            pass
            
            console.print(f"\n\n[green]✅ Streaming completed![/green]")
            console.print(f"   Chunks received: {chunks_received}")
            console.print(f"   Total characters: {len(full_content)}")
            
            return True
        except Exception as e:
            console.print(f"\n[red]❌ Streaming chat failed: {e}[/red]")
            return False


async def main():
    """Run all tests."""
    console.print(Panel(
        "[bold]🧪 nanobot HTTP API Test Suite[/bold]\n"
        "Make sure the server is running: [cyan]nanobot serve --port 8000[/cyan]",
        border_style="blue"
    ))
    
    base_url = "http://localhost:8000"
    
    # Run tests
    results = []
    
    results.append(("Health Check", await test_health_endpoint(base_url)))
    
    if all(r[1] for r in results):
        results.append(("Non-streaming Chat", await test_non_streaming_chat(base_url)))
        results.append(("Streaming Chat", await test_streaming_chat(base_url)))
    
    # Summary
    console.print("\n" + "="*60)
    console.print("[bold]📊 Test Summary[/bold]")
    
    for name, passed in results:
        status = "[green]✅ PASSED[/green]" if passed else "[red]❌ FAILED[/red]"
        console.print(f"   {name}: {status}")
    
    all_passed = all(r[1] for r in results)
    if all_passed:
        console.print("\n[bold green]🎉 All tests passed! Your API is working correctly![/bold green]")
    else:
        console.print("\n[bold red]⚠️ Some tests failed. Please check the server logs.[/bold red]")


if __name__ == "__main__":
    asyncio.run(main())
