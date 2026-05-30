from mcp.server.fastmcp import FastMCP
from fastapi import FastAPI
import uvicorn
import threading
import time
import requests
import gradio as gr

mcp = FastMCP("test")
fastapi_app = FastAPI()

# Just extract the underlying starlette router and use it.
sse = mcp.sse_app(mount_path="/mcp")

# Because mount doesn't play well with gradio mount, we can try to merge them manually or use a sub-app
# Let's inspect sse_app routes
for r in sse.routes:
    print("SSE Route:", r.path)
