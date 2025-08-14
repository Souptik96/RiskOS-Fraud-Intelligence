import os
import json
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
# Utils / Logging
# =========================
def _log_ex(prefix: str, e: Exception):
    import traceback
    print(f"{prefix}: {e}")
    print(traceback.format_exc())

# =========================
# Initialize components
# =========================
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
# LLM Clients (Text Generation)
# =========================
DEFAULT_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"
QWEN_MODEL_ID = "Qwen/Qwen2.5-Coder-32B-Instruct"

client_ministral = None
client_qwen = None

if HF_TOKEN:
    try:
        client_ministral = InferenceClient(model=DEFAULT_MODEL_ID, token=HF_TOKEN, timeout=60)
        print(f"✅ Initialized HF client: {DEFAULT_MODEL_ID}")
    except Exception as e:
        _log_ex(f"⚠️ Failed to initialize {DEFAULT_MODEL_ID}", e)

    try:
        client_qwen = InferenceClient(model=QWEN_MODEL_ID, token=HF_TOKEN, timeout=60)
        print(f"✅ Initialized HF client: {QWEN_MODEL_ID}")
    except Exception as e:
        _log_ex(f"⚠️ Failed to initialize {QWEN_MODEL_ID}", e)
else:
    print("⚠️ No HF_TOKEN provided - chatbot functionality will be limited")

# FIXED: Match the model labels with what's used in the Gradio interface
MODEL_LABELS = {
    "Mistral-7B-Instruct-v0.2": {"id": DEFAULT_MODEL_ID, "client": lambda: client_ministral},
    "Qwen2.5-Coder-32B-Instruct": {"id": QWEN_MODEL_ID, "client": lambda: client_qwen},
}

# System prompt for chat completion
SYSTEM_PROMPT = "You are a helpful fraud detection analyst AI. Be concise, clear, and practical."

def build_messages(user_msg: str) -> list:
    # Chat completion format with system and user messages
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg}
    ]

# =========================
# Fraud Detector Functions
# =========================
def register_user(username: str, password: str, email: str):
    if not db:
        return "Database not available"
    if not username or not password:
        return "Username and password required"
    
    print(f"🔄 Attempting to register user: '{username}'")
    try:
        ok = db.create_user(username=username, password=password, email=email)
        if ok:
            # Debug: List all users after registration
            db.list_users()
            return "✅ Registered successfully"
        else:
            return "❌ Registration failed (username taken or database error)"
    except Exception as e:
        print(f"Registration error: {e}")
        return f"❌ Registration error: {e}"

def login_user(username: str, password: str):
    if not db:
        return "", "Database not available"
    if not username or not password:
        return "", "Username and password required"
    
    print(f"🔄 Attempting to login user: '{username}'")
    try:
        # Debug: List all users before authentication
        db.list_users()
        
        user_id = db.authenticate_user(username, password)
        if user_id:
            token = f"session-{user_id}-{int(datetime.utcnow().timestamp())}"
            SESSIONS[token] = user_id
            print(f"✅ Login successful. Token: {token}")
            return token, f"✅ Logged in as {username} (ID: {user_id})"
        else:
            return "", "❌ Invalid credentials - please check username and password"
    except Exception as e:
        print(f"Login error: {e}")
        return "", f"❌ Login error: {e}"

def debug_database():
    """Debug function to check database state"""
    if not db:
        return "Database not available"
    
    try:
        users = db.list_users()
        return f"Found {len(users)} users in database"
    except Exception as e:
        return f"Error checking database: {e}"

def process_file(session_token: str, file, rag_query: str = ""):
    if session_token not in SESSIONS:
        return "❌ Please log in first", {}, {}, ""
    if not file:
        return "❌ Please upload a CSV file", {}, {}, ""

    user_id = SESSIONS[session_token]
    print(f"🔄 Processing file for user {user_id}")

    try:
        # Read CSV file
        try:
            df = pd.read_csv(file.name)
            print(f"✅ CSV loaded successfully: {len(df)} rows, {len(df.columns)} columns")
        except Exception as e:
            print(f"❌ CSV reading failed: {e}")
            return f"❌ Error reading CSV: {e}", {}, {}, ""

        # Validate required columns
        required_cols = {"transaction_id", "timestamp", "amount", "description", "merchant"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            return f"❌ CSV missing required columns: {missing_cols}", {}, {}, ""
        
        print(f"✅ CSV validation passed")

        # Store transactions in database
        if db:
            try:
                db.store_transactions(user_id, df)
                print("✅ Transactions stored in database")
            except Exception as e:
                _log_ex("Storing transactions failed", e)

        # Add to RAG store
        if rag:
            try:
                texts = df.apply(
                    lambda x: f"txn_id:{x['transaction_id']} amount:{x['amount']} merchant:{x['merchant']} desc:{x.get('description','')}",
                    axis=1
                ).tolist()
                metadatas = df.to_dict(orient="records")
                rag.add(texts=texts, metadatas=metadatas)
                print("✅ Transactions added to RAG store")
            except Exception as e:
                _log_ex("RAG add failed", e)

        # Velocity detection
        velocity_flags = []
        try:
            velocity_flags = detect_burst(df, window_minutes=10, threshold=5)
            print(f"✅ Velocity detection completed: {len(velocity_flags)} flags")
        except Exception as e:
            _log_ex("Velocity detection failed", e)

        # Amount anomaly detection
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
            print(f"✅ Amount anomaly detection completed: {len(amount_flags)} flags")
        except Exception as e:
            _log_ex("Amount anomaly detection failed", e)

        all_flagged = velocity_flags + amount_flags
        print(f"📊 Total flagged transactions: {len(all_flagged)}")

        # RAG query processing
        rag_results = []
        if rag_query and rag:
            try:
                rag_results = rag.query(rag_query, k=5)
                print(f"✅ RAG query completed: {len(rag_results)} results")
            except Exception as e:
                _log_ex("RAG query failed", e)

        # AI Analysis with multiple fallbacks
        context = {
            "num_transactions": len(df),
            "velocity_flags": len(velocity_flags),
            "amount_flags": len(amount_flags),
            "rag_snippets": rag_results[:3]
        }
        
        # Generate AI analysis with fallback options
        llm_output = "Analysis complete. Check flagged transactions below."
        
        # Try model_router first
        if model_router:
            try:
                prompt = f"""
You are a financial fraud analyst. Analyze the transactions and provide a concise report and remediation steps.
Context: {json.dumps(context, default=str)}
"""
                llm_output = model_router.run(prompt, task="analysis")
                print("✅ Model router analysis successful")
            except Exception as e:
                _log_ex("Model router run failed", e)
                llm_output = None
        
        # Fallback to direct HF client if model_router fails
        if llm_output is None or llm_output == "Analysis complete. Check flagged transactions below.":
            try:
                if client_ministral:  # Try Mistral first
                    messages = build_messages(f"""
Analyze these fraud detection results:
- Total transactions: {len(df)}
- Velocity anomalies: {len(velocity_flags)} 
- Amount anomalies: {len(amount_flags)}
- Total flagged: {len(all_flagged)}

Provide a brief risk assessment and recommend next steps.
""")
                    response = client_ministral.chat_completion(
                        messages=messages,
                        max_tokens=300,
                        temperature=0.3
                    )
                    
                    # Extract response text
                    if hasattr(response, 'choices') and len(response.choices) > 0:
                        llm_output = response.choices[0].message.content
                    elif isinstance(response, dict) and 'choices' in response:
                        llm_output = response['choices'][0]['message']['content']
                    else:
                        llm_output = str(response)
                    
                    print("✅ Direct HF client analysis successful")
                
            except Exception as e:
                _log_ex("Direct HF client analysis failed", e)
                # Final fallback with detailed context
                llm_output = f"""
🔍 FRAUD ANALYSIS REPORT

📊 Transaction Summary:
• Total transactions processed: {len(df)}
• Transactions flagged: {len(all_flagged)}
• Velocity anomalies detected: {len(velocity_flags)}
• Amount anomalies detected: {len(amount_flags)}

⚠️ Risk Assessment:
{"• HIGH RISK - Multiple fraud indicators detected" if len(all_flagged) > 5 else "• MEDIUM RISK - Some suspicious patterns found" if len(all_flagged) > 0 else "• LOW RISK - No major anomalies detected"}

🎯 Recommended Actions:
{"• Immediate manual review required\n• Consider blocking suspicious accounts\n• Notify compliance team" if len(all_flagged) > 3 else "• Review flagged transactions\n• Monitor for additional patterns" if len(all_flagged) > 0 else "• Continue standard monitoring"}

📋 Next Steps:
• Review detailed flagged transactions below
• Download reports for compliance records
• Set up additional monitoring if needed
"""

        # Generate reports
        report_paths = {}
        if all_flagged:
            try:
                ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
                csv_path = os.path.join(DATA_DIR, f"fraud_report_{user_id}_{ts}.csv")
                pdf_path = os.path.join(DATA_DIR, f"fraud_report_{user_id}_{ts}.pdf")

                generate_csv_report(all_flagged, csv_path)
                generate_pdf_report(all_flagged, pdf_path)
                report_paths = {"csv": csv_path, "pdf": pdf_path}
                print(f"✅ Reports generated: CSV and PDF")
            except Exception as e:
                _log_ex("Report generation failed", e)

        # Send alerts
        if all_flagged:
            try:
                admin = ADMIN_EMAIL
                if admin and emailer:
                    emailer.send_alert(
                        recipient=admin,
                        subject=f"Fraud Alert for user {user_id}",
                        body=f"Detected {len(all_flagged)} suspicious txns. See attached.",
                        attachment=pdf_path if 'pdf_path' in locals() else None
                    )
                if slacknot:
                    slacknot.send(f"Fraud Alert: user {user_id} has {len(all_flagged)} flagged transactions.")
                print("✅ Alerts sent")
            except Exception as e:
                _log_ex("Alert sending failed", e)

        status_msg = f"✅ Analysis complete. Found {len(all_flagged)} suspicious transactions."
        print(f"🎉 Processing completed successfully")
        return llm_output, all_flagged, report_paths, status_msg

    except Exception as e:
        error_msg = f"❌ Processing error: {e}"
        _log_ex("Overall processing error", e)
        return error_msg, {}, {}, ""

# =========================
# Chatbot (Chat Completion)
# =========================
def respond(message, history, model_choice):
    # Guard: empty message
    if not message or not message.strip():
        yield history
        return

    # Debug: print what model was selected
    print(f"Selected model: '{model_choice}'")
    print(f"Available models: {list(MODEL_LABELS.keys())}")

    # Resolve model/client
    info = MODEL_LABELS.get(model_choice)
    if not info:
        history.append([message, f"❌ Unknown model selected: '{model_choice}'. Available: {list(MODEL_LABELS.keys())}"])
        yield history
        return

    client = info["client"]()
    if client is None:
        history.append([message, "❌ Selected model not available. Check HF_TOKEN in Space secrets."])
        yield history
        return

    # Add placeholder assistant message
    history.append([message, ""])
    try:
        messages = build_messages(message)

        # Use chat_completion instead of text_generation
        response = client.chat_completion(
            messages=messages,
            max_tokens=512,
            temperature=0.7,
            # stream=False,  # Set to False for single response
        )

        # Extract text from response
        if hasattr(response, 'choices') and len(response.choices) > 0:
            # Standard OpenAI-style response
            text = response.choices[0].message.content
        elif isinstance(response, dict) and 'choices' in response:
            # Dict-style response
            text = response['choices'][0]['message']['content']
        elif hasattr(response, 'content'):
            # Direct content attribute
            text = response.content
        elif isinstance(response, str):
            # Direct string response
            text = response
        else:
            # Fallback - convert to string
            text = str(response)

        history[-1][1] = text.strip() if text else "❌ Empty response."
        yield history

    except Exception as e:
        _log_ex("Chatbot chat_completion failed", e)
        history[-1][1] = f"❌ Error: {e}"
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
        
        # Debug section
        gr.Markdown("### 🐛 Debug (for troubleshooting)")
        debug_btn = gr.Button("📋 Check Database", variant="secondary")
        debug_msg = gr.Textbox(label="Debug Info", interactive=False)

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
            # FIXED: Match the model choices with MODEL_LABELS keys
            model_choice = gr.Radio(
                ["Mistral-7B-Instruct-v0.2", "Qwen2.5-Coder-32B-Instruct"],
                value="Mistral-7B-Instruct-v0.2",
                label="Select Model",
                scale=1
            )

    # Event handlers for Fraud Detector
    reg_btn.click(fn=register_user, inputs=[reg_user, reg_pass, reg_email], outputs=[reg_msg])
    login_btn.click(fn=login_user, inputs=[login_user_tb, login_pass_tb], outputs=[token_out, login_msg])
    debug_btn.click(fn=debug_database, inputs=[], outputs=[debug_msg])
    analyze_btn.click(fn=process_file, inputs=[session_token_tb, csv_file, rag_query_tb], outputs=[analysis_out, flagged_out, reports_out, status_out])

    # Event handlers for Chatbot (call respond first, then clear input)
    msg.submit(respond, [msg, chatbot, model_choice], chatbot).then(
        lambda: "", None, msg
    )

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
    demo.launch(server_name="0.0.0.0", server_port=7860)