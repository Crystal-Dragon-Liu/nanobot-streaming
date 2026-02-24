"""Startup script for nanobot HTTP API Event server."""

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "nanobot.channels.http_apiEvent:app",
        host="0.0.0.0",
        port=8001,
        reload=True
    )
