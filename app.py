import os
import json
import tempfile
from datetime import datetime
import pandas as pd
import gradio as gr
from huggingface_hub import InferenceClient

# local modules
from database import DatabaseManager
from models import ModelRouter
from velocity import detect_burst
from export_utils import generate_csv_report, generate_pdf_report
from alerts import EmailNotifier, SlackNotifier
from rag import RAGStore

# =========================
# Config from environment
# =========================
HF_TOKEN = os.getenv("HF_TOKEN", "")
ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "")
SLACK_WEBHOOK = os.getenv("SLACK_WEBHOOK", "")

# =========================
# Data dirs (writeable in HF Spaces)
# =========================
DATA_DIR = os.path.join(os.getcwd(), "app_data")
os.makedirs(DATA_DIR, exist_ok=True)

DB_PATH = os.path.join(DATA_DIR, "fraud_detector.db")
VECTOR_DIR = os.path.join(DATA_DIR, "chroma_collection")

# =========================
# Initialize components
# =========================
def _log_ex(prefix: str, e: Exception):
    import traceback
    print(f"{prefix}: {e}")
    print(traceback.format_exc())

try:
    db = DatabaseManager(DB_PATH)
    print("✅ Database initialized")
except Exception as e:
    _log_ex("Warning: Database initialization failed", e)
    db = None

try:
    rag = RAGStore(collection_dir=VECTOR_DIR)
    print("✅ RAG store initialized")
except Exception as e:
    _log_ex("Warning: RAG store initialization failed", e)
    rag = None

try:
    model_router = ModelRouter(hf_token=HF_TOKEN)
    print("✅ Model router initialized")
except Exception as e:
    _log_ex("Warning: Model router initialization failed", e)
    model_router = None

try:
    emailer = EmailNotifier()
    print("✅ Email notifier ready")
except Exception as e:
    _log_ex("Warning: Email notifier initialization failed", e)
    emailer = None

try:
    slacknot = SlackNotifier(SLACK_WEBHOOK) if SLACK_WEBHOOK else None
    if slacknot:
        print("✅ Slack notifier ready")
except Exception as e:
    _log_ex("Warning: Slack notifier initialization failed", e)
    slacknot = None

# simple in-memory session (for demo only)
SESSIONS = {}

# =========================
# LLM Clients
# =========================
DEFAULT_MODEL_ID = "mistralai/Ministral-8B-Instruct-2410"
QWEN_MODEL_ID = "Qwen/Qwen2.5-Coder-32B-Instruct"

client_ministral = None
client_qwen = None

if HF_TOKEN:
    try:
        client_ministral = InferenceClient(model=DEFAULT_MODEL_ID, token=HF_TOKEN)
        print(f"✅ Initialized HF client: {DEFAULT_MODEL_ID}")
    except Exception as e:
        _log_ex(f"⚠️ Failed to initialize {DEFAULT_MODEL_ID}", e)

    try:
        client_qwen = InferenceClient(model=QWEN_MODEL_ID, token=HF_TOKEN)
        print(f"✅ Initialized HF client: {QWEN_MODEL_ID}")
    except Exception as e:
        _log_ex(f"⚠️ Failed to initialize {QWEN_MODEL_ID}", e)
else:
    print("⚠️ No HF_TOKEN provided - chatbot functionality will be limited")

# Map UI labels to clients/IDs
MODEL_LABELS = {
    "Ministral-8B": {"id": DEFAULT_MODEL_ID, "client": lambda: client_ministral},
    "Qwen2.5-Coder-32B": {"id": QWEN_MODEL_ID, "client": lambda: client_qwen},
}

# =========================
# Fraud Detector Functions
# =========================
def register_user(username: str, password: str, email: str):
    if not db:
        return "Database not available"

    if not username or not password:
        return "Username and password required"

    try:
        ok = db.create_user(username=username, password=password, email=email)
        return "✅ Registered successfully" if ok else "❌ Registration failed (username taken)."
    except Exception as e:
        return f"❌ Registration error: {e}"

def login_user(username: str, password: str):
    if not db:
        return "", "Database not available"

    if not username or not password:
        return "", "Username and password required"

    try:
        user_id = db.authenticate_user(username, password)
        if user_id:
            token = f"session-{user_id}-{int(datetime.utcnow().timestamp())}"
            SESSIONS[token] = user_id
            return token, f"✅ Logged in as {username}"
        else:
            return "", "❌ Invalid credentials"
    except Exception as e:
        return "", f"❌ Login error: {e}"

def process_file(session_token: str, file, rag_query: str = ""):
    if session_token not in SESSIONS:
        return "❌ Please log in first", {}, {}, ""

    if not file:
        return "❌ Please upload a CSV file", {}, {}, ""

    user_id = SESSIONS[session_token]

    try:
        df = pd.read_csv(file.name)
    except Exception as e:
        return f"❌ Error reading CSV: {e}", {}, {}, ""

    # Basic validation
    required_cols = {"transaction_id", "timestamp", "amount", "description", "merchant"}
    if not required_cols.issubset(set(df.columns)):
        return f"❌ CSV missing required columns: {required_cols - set(df.columns)}", {}, {}, ""

    try:
        # store transactions
        if db:
            try:
                db.store_transactions(user_id, df)
            except Exception as e:
                _log_ex("Storing transactions failed", e)

        # add to RAG (texts + metadata)
        if rag:
            try:
                texts = df.apply(
                    lambda x: f"txn_id:{x['transaction_id']} amount:{x['amount']} merchant:{x['merchant']} desc:{x.get('description','')}",
                    axis=1
                ).tolist()
                metadatas = df.to_dict(orient="records")
                rag.add(texts=texts, metadatas=metadatas)
            except Exception as e:
                _log_ex("RAG add failed", e)

        # velocity detection
        try:
            velocity_flags = detect_burst(df, window_minutes=10, threshold=5)
        except Exception as e:
            _log_ex("Velocity detection failed", e)
            velocity_flags = []

        # simple anomaly detection (z-score based)
        amount_flags = []
        try:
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
                            "risk_score": float(min(z/3.0, 1.0))
                        })
        except Exception as e:
            _log_ex("Amount anomaly detection failed", e)

        all_flagged = velocity_flags + amount_flags

        # RAG lookup if requested
        rag_results = []
        if rag_query and rag:
            try:
                rag_results = rag.query(rag_query, k=5)
            except Exception as e:
                _log_ex("RAG query failed", e)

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
        llm_output = "Analysis complete. Check flagged transactions below."
        if model_router:
            try:
                llm_output = model_router.run(prompt, task="analysis")
            except Exception as e:
                _log_ex("Model router run failed", e)
                llm_output = f"AI analysis unavailable. Manual review recommended for {len(all_flagged)} flagged transactions."

        # generate reports if flagged
        report_paths = {}
        if all_flagged:
            ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            csv_path = os.path.join(DATA_DIR, f"fraud_report_{user_id}_{ts}.csv")
            pdf_path = os.path.join(DATA_DIR, f"fraud_report_{user_id}_{ts}.pdf")

            try:
                generate_csv_report(all_flagged, csv_path)
                generate_pdf_report(all_flagged, pdf_path)
                report_paths = {"csv": csv_path, "pdf": pdf_path}
            except Exception as e:
                _log_ex("Report generation failed", e)

            # send alerts
            try:
                admin = ADMIN_EMAIL
                if admin and emailer:
                    emailer.send_alert(
                        recipient=admin,
                        subject=f"Fraud Alert for user {user_id}",
                        body=f"Detected {len(all_flagged)} suspicious txns. See attached.",
                        attachment=pdf_path
                    )
                if slacknot:
                    slacknot.send(f"Fraud Alert: user {user_id} has {len(all_flagged)} flagged transactions.")
            except Exception as e:
                _log_ex("Alert sending failed", e)

        status_msg = f"✅ Analysis complete. Found {len(all_flagged)} suspicious transactions."
        return llm_output, all_flagged, report_paths, status_msg

    except Exception as e:
        _log_ex("Processing error", e)
        return f"❌ Processing error: {e}", {}, {}, ""

# =========================
# Chatbot Functions
# =========================
def _append_history(history, user, bot):
    """history is a list of [user, bot] tuples for gr.Chatbot default type"""
    history.append([user, bot])
    return history

def respond(message, history, model_choice):
    # Guard: empty message
    if not message or not message.strip():
        yield history
        return

    # Resolve model/client
    info = MODEL_LABELS.get(model_choice)
    if not info:
        history = _append_history(history, message, "❌ Unknown model selected.")
        yield history
        return

    client = info["client"]()
    if client is None:
        history = _append_history(history, message, "❌ Selected model not available. Check HF_TOKEN in Space secrets.")
        yield history
        return

    # Add placeholder assistant message
    history = _append_history(history, message, "")
    try:
        response_text = ""

        # Try streaming chat-completions first
        try:
            stream = client.chat_completion(
                messages=[{"role": "user", "content": message}],
                max_tokens=512,
                stream=True,
            )
            for chunk in stream:
                # Handle dict or object chunk formats defensively
                delta = ""
                try:
                    # dict-like
                    if isinstance(chunk, dict):
                        choices = chunk.get("choices") or []
                        if choices:
                            delta = (choices[0].get("delta") or {}).get("content", "") or ""
                    else:
                        # object-like
                        if hasattr(chunk, "choices") and chunk.choices:
                            d = getattr(chunk.choices[0], "delta", None)
                            if d is not None:
                                delta = getattr(d, "content", "") or ""
                except Exception as pe:
                    _log_ex("Parsing streaming chunk failed", pe)
                    delta = ""

                if delta:
                    response_text += delta
                    history[-1][1] = response_text
                    yield history

            # If streaming produced nothing, fall back
            if not response_text:
                raise RuntimeError("Streaming returned no content; falling back.")
        except Exception as stream_err:
            _log_ex("Streaming chat_completion failed", stream_err)
            # Fallback #1: non-streaming chat completion
            try:
                comp = client.chat_completion(
                    messages=[{"role": "user", "content": message}],
                    max_tokens=512,
                    stream=False,
                )
                # Handle dict or object
                text = ""
                if isinstance(comp, dict):
                    choices = comp.get("choices") or []
                    if choices:
                        text = (choices[0].get("message") or {}).get("content", "") or ""
                else:
                    if hasattr(comp, "choices") and comp.choices:
                        msg = getattr(comp.choices[0], "message", None)
                        if msg is not None:
                            text = getattr(msg, "content", "") or ""
                response_text = text or "❌ Empty response from model."
                history[-1][1] = response_text
                yield history
            except Exception as comp_err:
                _log_ex("Non-streaming chat_completion failed", comp_err)
                # Fallback #2: text generation (for non-chat models)
                try:
                    tg = client.text_generation(
                        prompt=message,
                        max_new_tokens=512,
                        temperature=0.7,
                        do_sample=True,
                    )
                    response_text = tg if isinstance(tg, str) else str(tg)
                    history[-1][1] = response_text
                    yield history
                except Exception as tg_err:
                    _log_ex("text_generation fallback failed", tg_err)
                    history[-1][1] = "❌ Error: LLM request failed. Check logs."
                    yield history

    except Exception as e:
        _log_ex("Chatbot respond() failed", e)
        history[-1][1] = f"❌ Error: {str(e)}"
        yield history

def user_submit(message, history, model_choice):
    # clear the textbox but keep history as-is (respond will append)
    return "", history

# =========================
# Gradio UI
# =========================
with gr.Blocks(css=".output_json {height:300px;}", title="🔍 Fraud Detector Analyst") as demo:
    gr.Markdown("# 🔍 Fraud Detector Analyst — HF Spaces (Gradio)")
    gr.Markdown("Upload transaction data to detect fraud patterns using AI analysis and velocity detection.")

    with gr.Tab("🔐 Authentication"):
        gr.Markdown("### Register New Account")
        with gr.Row():
            reg_user = gr.Textbox(label="Username", placeholder="Enter username")
            reg_pass = gr.Textbox(label="Password", type="password", placeholder="Enter password")
            reg_email = gr.Textbox(label="Email", placeholder="Enter email (optional)")
        reg_btn = gr.Button("📝 Register", variant="primary")
        reg_msg = gr.Textbox(label="Registration Status", interactive=False)

        gr.Markdown("### Login to Existing Account")
        with gr.Row():
            login_user_tb = gr.Textbox(label="Username", placeholder="Enter username")
            login_pass_tb = gr.Textbox(label="Password", type="password", placeholder="Enter password")
        login_btn = gr.Button("🔑 Login", variant="primary")
        token_out = gr.Textbox(label="Session Token", interactive=False)
        login_msg = gr.Textbox(label="Login Status", interactive=False)

    with gr.Tab("📊 Fraud Analysis"):
        gr.Markdown("### Upload Transaction Data")
        gr.Markdown("**Required CSV columns:** `transaction_id`, `timestamp`, `amount`, `description`, `merchant`")

        session_token_tb = gr.Textbox(label="Session Token (from login)", placeholder="Paste your session token here")
        csv_file = gr.File(label="📄 Upload transactions CSV (.csv)", file_types=[".csv"])
        rag_query_tb = gr.Textbox(label="🔍 RAG Query (optional)", placeholder="e.g., 'similar gift card purchases'")
        analyze_btn = gr.Button("🔍 Analyze Transactions", variant="primary", size="lg")

        with gr.Row():
            analysis_out = gr.Textbox(label="🤖 AI Analysis", lines=8, interactive=False)
            status_out = gr.Textbox(label="📋 Status", lines=2, interactive=False)

        with gr.Row():
            flagged_out = gr.JSON(label="⚠️ Flagged Transactions")
            reports_out = gr.JSON(label="📄 Generated Reports")

    with gr.Tab("💬 Chatbot"):
        gr.Markdown("### 🛡 Fraud Detector Chatbot")
        gr.Markdown("Ask questions about fraud detection, transaction analysis, or get general assistance.")

        # IMPORTANT: default type uses list of [user, bot] pairs
        chatbot = gr.Chatbot(height=400, show_label=False)

        with gr.Row():
            msg = gr.Textbox(
                label="Your message",
                placeholder="Ask about fraud patterns, transaction analysis, etc...",
                scale=4
            )
            model_choice = gr.Radio(
                ["Ministral-8B", "Qwen2.5-Coder-32B"],
                value="Ministral-8B",
                label="Select Model",
                scale=1
            )

    # Event handlers for Fraud Detector
    reg_btn.click(fn=register_user, inputs=[reg_user, reg_pass, reg_email], outputs=[reg_msg])
    login_btn.click(fn=login_user, inputs=[login_user_tb, login_pass_tb], outputs=[token_out, login_msg])
    analyze_btn.click(fn=process_file, inputs=[session_token_tb, csv_file, rag_query_tb], outputs=[analysis_out, flagged_out, reports_out, status_out])

    # Event handlers for Chatbot
    # msg.submit(user_submit, [msg, chatbot, model_choice], [msg, chatbot]).then(
    #    respond, [msg, chatbot, model_choice], chatbot )
    
    msg.submit(respond, [msg, chatbot, model_choice], chatbot).then(
        lambda: "", None, msg)


    # Add sample data format
    gr.Markdown("""
    ### 📋 Sample CSV Format:
    ```csv
    transaction_id,timestamp,amount,description,merchant
    TXN001,2024-01-15 10:30:00,25.99,Coffee Purchase,Starbucks
    TXN002,2024-01-15 10:31:00,1500.00,Gift Card Purchase,Amazon
    TXN003,2024-01-15 10:32:00,2000.00,Wire Transfer,Bank Transfer
    ```
    """)

if __name__ == "__main__":
    # Launch with public iface in Spaces
    demo.launch(server_name="0.0.0.0", server_port=7860)