from mcp.server.fastmcp import FastMCP
from fastapi import FastAPI
import uvicorn
import threading
import time
import requests
import gradio as gr

mcp = FastMCP("test")
fastapi_app = FastAPI()

# If we mount to /mcp, the path is /mcp/sse
mcp_app = mcp.sse_app(mount_path="/mcp")

fastapi_app.mount("/mcp", mcp_app)

@fastapi_app.get("/health")
def health(): return {}

with gr.Blocks() as gradio_app:
    gr.Markdown("Hello")

# Gradio's mount intercepts EVERYTHING if path="/"
# To fix this, we can mount gradio to /ui and redirect from /
app = gr.mount_gradio_app(fastapi_app, gradio_app, path="/ui")

def check():
    time.sleep(3)
    try:
        print("Health:", requests.get("http://127.0.0.1:8002/health").status_code)
        print("Gradio:", requests.get("http://127.0.0.1:8002/ui/").status_code)
        print("MCP SSE:", requests.get("http://127.0.0.1:8002/mcp/sse").status_code)
    except Exception as e:
        print(e)
    finally:
        import os
        os._exit(0)

t = threading.Thread(target=check, daemon=True)
t.start()

uvicorn.run(app, host="127.0.0.1", port=8002, log_level="error")
