import os
import gradio as gr
from huggingface_hub import InferenceClient

# Get your HF API token from environment variable
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("Please set HF_TOKEN environment variable.")

# Default model: Ministral-8B
DEFAULT_MODEL = "mistralai/Ministral-8B-Instruct-2410"
ALTERNATE_MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"

# Initialize clients
client_ministral = InferenceClient(model=DEFAULT_MODEL, token=HF_TOKEN)
client_qwen = InferenceClient(model=ALTERNATE_MODEL, token=HF_TOKEN)

def respond(message, history, model_choice):
    if model_choice == "Ministral-8B":
        client = client_ministral
    else:
        client = client_qwen

    response_text = ""
    for response in client.chat_completion(
        messages=[{"role": "user", "content": message}],
        max_tokens=512,
        stream=True
    ):
        delta = response.choices[0].delta.content or ""
        response_text += delta
        yield response_text

with gr.Blocks() as demo:
    gr.Markdown("# 🛡 Fraud Detector Chatbot (Ministral/Qwen)")

    chatbot = gr.Chatbot(height=400)
    msg = gr.Textbox(label="Your message")
    model_choice = gr.Radio(
        ["Ministral-8B", "Qwen3-Coder-30B"], value="Ministral-8B", label="Select Model"
    )

    def user_submit(message, history, model_choice):
        history = history + [[message, None]]
        return "", history

    msg.submit(user_submit, [msg, chatbot, model_choice], [msg, chatbot]) \
       .then(respond, [msg, chatbot, model_choice], chatbot)

demo.queue().launch()