"""Advanced client with beautiful UI using Rich library."""

import asyncio
import json
from typing import Optional, Dict, Any
import httpx
from rich.console import Console
from rich.panel import Panel
from rich.status import Status
from rich.text import Text
from rich.live import Live

console = Console()


class AdvancedStreamClient:
    """Advanced client with beautiful UI."""
    
    def __init__(self, base_url: str = "http://localhost:8001/v1"):
        self.base_url = base_url
        self.client = httpx.AsyncClient(timeout=300.0)
    
    async def chat(self, messages: list[dict], model: str = "deepseek-chat"):
        """Send a chat request and stream the response."""
        
        console.print("\n")
        console.print(Panel(
            Text("👤 User: ", style="bold blue") + Text(messages[-1]["content"], style="blue"),
            border_style="blue"
        ))
        
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": 0.7
        }
        
        try:
            async with self.client.stream("POST", url, json=payload) as response:
                response.raise_for_status()
                
                assistant_content = ""
                current_content = ""
                
                console.print("[bold green]🤖 Assistant:[/bold green]\n")
                
                with Live(Text("", style="green"), refresh_per_second=20) as live:
                    async for line in response.aiter_lines():
                        line = line.strip()
                        if not line:
                            continue
                        
                        if line.startswith("data: "):
                            data_str = line[6:]
                            
                            if data_str == "[DONE]":
                                break
                            
                            try:
                                data = json.loads(data_str)
                                
                                if data.get("choices"):
                                    choice = data["choices"][0]
                                    delta = choice.get("delta", {})
                                    
                                    if "content" in delta and delta["content"] is not None:
                                        content = delta["content"]
                                        current_content += content
                                        live.update(Text(current_content, style="green"))
                                        
                                        if choice.get("finish_reason") == "stop":
                                            break
                            except Exception:
                                pass
                
                console.print("\n[bold green]✅ Response complete![/bold green]\n")
                return current_content
                
        except httpx.HTTPStatusError as e:
            console.print(f"\n[bold red]❌ HTTP Error: {e.response.status_code}[/bold red]")
            console.print(f"[red]{e.response.text}[/red]")
        except Exception as e:
            console.print(f"\n[bold red]❌ Error: {str(e)}[/bold red]")
            import traceback
            traceback.print_exc()
    
    async def close(self):
        """Close the client."""
        await self.client.aclose()


async def interactive_chat():
    """Interactive chat mode."""
    
    console.print(Panel(
        "[bold cyan]🚀 Nanobot Advanced Streaming Client[/bold cyan]\n"
        "[dim]Type your message and press Enter. Type 'quit' or 'exit' to end.[/dim]",
        title="Welcome",
        border_style="cyan"
    ))
    
    client = AdvancedStreamClient()
    messages = []
    
    try:
        while True:
            console.print("\n")
            user_input = console.input("[bold blue]👤 You: [/bold blue]")
            
            if user_input.lower() in ["quit", "exit", "q"]:
                console.print("\n[bold yellow]👋 Goodbye![/bold yellow]\n")
                break
            
            if not user_input.strip():
                continue
            
            messages.append({"role": "user", "content": user_input})
            
            response = await client.chat(messages)
            if response:
                messages.append({"role": "assistant", "content": response})
    
    except KeyboardInterrupt:
        console.print("\n\n[bold yellow]👋 Goodbye![/bold yellow]\n")
    finally:
        await client.close()


async def main():
    """Main function."""
    await interactive_chat()


if __name__ == "__main__":
    asyncio.run(main())
