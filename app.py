import os
<<<<<<< HEAD
import json
import tempfile
from datetime import datetime
import pandas as pd
import gradio as gr

# local modules
from database import DatabaseManager
from models import ModelRouter
from velocity import detect_burst
from export_utils import generate_csv_report, generate_pdf_report
from alerts import EmailNotifier, SlackNotifier
from rag import RAGStore

# config from env
HF_TOKEN = os.getenv("HF_TOKEN", "")
ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "")
SLACK_WEBHOOK = os.getenv("SLACK_WEBHOOK", "")

# initialize components (persistent storage under /data)
DATA_DIR = "/data"
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "fraud_detector.db")
VECTOR_DIR = os.path.join(DATA_DIR, "chroma_collection")

db = DatabaseManager(DB_PATH)
rag = RAGStore(collection_dir=VECTOR_DIR)
model_router = ModelRouter(hf_token=HF_TOKEN)
emailer = EmailNotifier()
slacknot = SlackNotifier(SLACK_WEBHOOK) if SLACK_WEBHOOK else None

# simple in-memory session (for demo only)
SESSIONS = {}

def register_user(username: str, password: str, email: str):
    ok = db.create_user(username=username, password=password, email=email)
    return "Registered" if ok else "Registration failed (username taken)."

def login_user(username: str, password: str):
    user_id = db.authenticate_user(username, password)
    if user_id:
        token = f"session-{user_id}-{int(datetime.utcnow().timestamp())}"
        SESSIONS[token] = user_id
        return token, f"Logged in as {username}"
    else:
        return "", "Invalid credentials"

def process_file(session_token: str, file, rag_query: str = ""):
    if session_token not in SESSIONS:
        return "Please log in", {}, {}, ""
    user_id = SESSIONS[session_token]
    try:
        df = pd.read_csv(file.name)
    except Exception as e:
        return f"Error reading CSV: {e}", {}, {}, ""

    # Basic validation
    required_cols = {"transaction_id", "timestamp", "amount", "description", "merchant"}
    if not required_cols.issubset(set(df.columns)):
        return f"CSV missing required columns: {required_cols}", {}, {}, ""

    # store transactions
    db.store_transactions(user_id, df)

    # add to RAG (texts + metadata)
    texts = df.apply(lambda x: f"txn_id:{x['transaction_id']} amount:{x['amount']} merchant:{x['merchant']} desc:{x.get('description','')}", axis=1).tolist()
    metadatas = df.to_dict(orient="records")
    rag.add(texts=texts, metadatas=metadatas)

    # velocity detection
    velocity_flags = detect_burst(df, window_minutes=10, threshold=5)

    # run simple anomaly detection (z-score based) — small helper
    amount_flags = []
    if len(df) > 5:
        mean = df['amount'].mean()
        std = df['amount'].std()
        for _, row in df.iterrows():
            z = abs((row['amount'] - mean) / (std if std > 0 else 1))
            if z > 2.5 or row['amount'] > 1000:
                amount_flags.append({
                    "transaction": row.to_dict(),
                    "z_score": float(z),
                    "risk_factor": "amount_anomaly",
                    "risk_score": min(z/3.0, 1.0)
                })

    all_flagged = velocity_flags + amount_flags

    # RAG lookup if requested
    rag_results = []
    if rag_query:
        rag_results = rag.query(rag_query, k=5)

    # Prepare prompt context
    context = {
        "num_transactions": len(df),
        "velocity_flags": len(velocity_flags),
        "amount_flags": len(amount_flags),
        "rag_snippets": rag_results[:3]
    }
    prompt = f"""
You are a financial fraud analyst. Analyze the transactions and provide a concise report and remediation steps.
Context: {json.dumps(context, default=str)}
"""

    # pick model via router (Ministral -> default)
    llm_output = model_router.run(prompt, task="analysis")

    # generate reports if flagged
    report_paths = {}
    if all_flagged:
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(DATA_DIR, f"fraud_report_{user_id}_{ts}.csv")
        pdf_path = os.path.join(DATA_DIR, f"fraud_report_{user_id}_{ts}.pdf")
        generate_csv_report(all_flagged, csv_path)
        generate_pdf_report(all_flagged, pdf_path)
        report_paths = {"csv": csv_path, "pdf": pdf_path}

        # send alerts
        admin = ADMIN_EMAIL
        if admin:
            emailer.send_alert(recipient=admin,
                               subject=f"Fraud Alert for user {user_id}",
                               body=f"Detected {len(all_flagged)} suspicious txns. See attached.",
                               attachment=pdf_path)
        if slacknot:
            slacknot.send(f"Fraud Alert: user {user_id} has {len(all_flagged)} flagged transactions.")

    return llm_output, all_flagged, report_paths, f"Found {len(all_flagged)} suspicious transactions."

# Gradio UI
with gr.Blocks(css=".output_json {height:300px;}") as demo:
    gr.Markdown("# 🔍 Fraud Detector Analyst — HF Spaces (Gradio)")

    with gr.Tab("Auth"):
        with gr.Row():
            reg_user = gr.Textbox(label="Username")
            reg_pass = gr.Textbox(label="Password", type="password")
            reg_email = gr.Textbox(label="Email")
            reg_btn = gr.Button("Register")
            reg_msg = gr.Textbox(label="Message", interactive=False)

        with gr.Row():
            login_user_tb = gr.Textbox(label="Username")
            login_pass_tb = gr.Textbox(label="Password", type="password")
            login_btn = gr.Button("Login")
            token_out = gr.Textbox(label="Session Token", interactive=False)
            login_msg = gr.Textbox(label="Message", interactive=False)

    with gr.Tab("Analyze"):
        session_token_tb = gr.Textbox(label="Session Token (from login)")
        csv_file = gr.File(label="Upload transactions CSV (.csv)")
        rag_query_tb = gr.Textbox(label="RAG Query (optional)")
        analyze_btn = gr.Button("Analyze")
        analysis_out = gr.Textbox(label="LLM Analysis", lines=12, interactive=False)
        flagged_out = gr.JSON(label="Flagged Transactions")
        reports_out = gr.JSON(label="Reports (paths)")

    reg_btn.click(fn=register_user, inputs=[reg_user, reg_pass, reg_email], outputs=[reg_msg])
    login_btn.click(fn=login_user, inputs=[login_user_tb, login_pass_tb], outputs=[token_out, login_msg])
    analyze_btn.click(fn=process_file, inputs=[session_token_tb, csv_file, rag_query_tb], outputs=[analysis_out, flagged_out, reports_out, gr.Textbox(label="status")])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
=======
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
>>>>>>> e5e8209d0960e36a546985ba6fee94541ded8400
