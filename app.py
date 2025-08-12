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

# config from env
HF_TOKEN = os.getenv("HF_TOKEN", "")
ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "")
SLACK_WEBHOOK = os.getenv("SLACK_WEBHOOK", "")

# initialize components (use current working directory instead of /data)
# HF Spaces allows writing to the app directory
DATA_DIR = "./app_data"
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "fraud_detector.db")
VECTOR_DIR = os.path.join(DATA_DIR, "chroma_collection")

# Initialize components with error handling
db = None
rag = None
model_router = None
emailer = None
slacknot = None

try:
    db = DatabaseManager(DB_PATH)
    print("✅ Database initialized successfully.")
except Exception as e:
    print(f"❌ Warning: Database initialization failed: {e}")

try:
    rag = RAGStore(collection_dir=VECTOR_DIR)
    print("✅ RAG store initialized successfully.")
except Exception as e:
    print(f"❌ Warning: RAG store initialization failed: {e}")

try:
    model_router = ModelRouter(hf_token=HF_TOKEN)
    print("✅ Model router initialized successfully.")
except Exception as e:
    print(f"❌ Warning: Model router initialization failed: {e}")

try:
    emailer = EmailNotifier()
    print("✅ Email notifier initialized successfully.")
except Exception as e:
    print(f"❌ Warning: Email notifier initialization failed: {e}")

try:
    slacknot = SlackNotifier(SLACK_WEBHOOK) if SLACK_WEBHOOK else None
    if slacknot:
        print("✅ Slack notifier initialized successfully.")
except Exception as e:
    print(f"❌ Warning: Slack notifier initialization failed: {e}")

# simple in-memory session (for demo only)
SESSIONS = {}

# Chatbot model clients
DEFAULT_MODEL = "mistralai/Ministral-8B-Instruct-2410"
ALTERNATE_MODEL = "Qwen/Qwen2.5-Coder-32B-Instruct"
client_ministral = None
client_qwen = None

# Correctly initialize clients and handle potential errors
if HF_TOKEN:
    try:
        client_ministral = InferenceClient(model=DEFAULT_MODEL, token=HF_TOKEN)
        print(f"✅ Initialized Ministral client.")
    except Exception as e:
        print(f"⚠️ Failed to initialize Ministral client: {e}")
    try:
        client_qwen = InferenceClient(model=ALTERNATE_MODEL, token=HF_TOKEN)
        print(f"✅ Initialized Qwen client.")
    except Exception as e:
        print(f"⚠️ Failed to initialize Qwen client: {e}")
else:
    print("⚠️ No HF_TOKEN provided - chatbot functionality will be limited.")

# Fraud Detector Functions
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
            db.store_transactions(user_id, df)
        
        # add to RAG (texts + metadata)
        if rag:
            texts = df.apply(lambda x: f"txn_id:{x['transaction_id']} amount:{x['amount']} merchant:{x['merchant']} desc:{x.get('description','')}", axis=1).tolist()
            metadatas = df.to_dict(orient="records")
            rag.add(texts=texts, metadatas=metadatas)
        
        # velocity detection
        velocity_flags = detect_burst(df, window_minutes=10, threshold=5)

        # run simple anomaly detection (z-score based)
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
        if rag_query and rag:
            rag_results = rag.query(rag_query, k=5)

        # Prepare prompt context
        context = {
            "num_transactions": len(df),
            "velocity_flags": len(velocity_flags),
            "amount_flags": len(amount_flags),
            "rag_snippets": rag_results[:3]
        }
        prompt = f"""You are a financial fraud analyst. Analyze the transactions and provide a concise report and remediation steps.
Context: {json.dumps(context, default=str)}"""
        
        # pick model via router (Ministral -> default)
        llm_output = "Analysis complete. Check flagged transactions below."
        if model_router:
            try:
                llm_output = model_router.run(prompt, task="analysis")
            except Exception as e:
                llm_output = f"AI analysis unavailable: {e}. Manual review recommended for {len(all_flagged)} flagged transactions."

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
                print(f"Report generation failed: {e}")

            # send alerts
            try:
                admin = ADMIN_EMAIL
                if admin and emailer:
                    emailer.send_alert(recipient=admin,
                                       subject=f"Fraud Alert for user {user_id}",
                                       body=f"Detected {len(all_flagged)} suspicious txns. See attached.",
                                       attachment=pdf_path)
                if slacknot:
                    slacknot.send(f"Fraud Alert: user {user_id} has {len(all_flagged)} flagged transactions.")
            except Exception as e:
                print(f"Alert sending failed: {e}")
        
        status_msg = f"✅ Analysis complete. Found {len(all_flagged)} suspicious transactions."
        return llm_output, all_flagged, report_paths, status_msg
    except Exception as e:
        return f"❌ Processing error: {e}", {}, {}, ""

# Chatbot Functions
def respond(message, history, model_choice):
    if not message.strip():
        # Yield an empty message to prevent an error on an empty input
        yield ""
        return

    client = None
    if model_choice == "Ministral-8B" and client_ministral:
        client = client_ministral
    elif model_choice == "Qwen2.5-Coder-32B" and client_qwen:
        client = client_qwen
    
    if not client:
        yield "❌ Selected model not available. Please check HF_TOKEN configuration or try another model."
        return

    try:
        response_text = ""
        # The `chat_completion` method returns a generator for streaming
        for response in client.chat_completion(
            messages=[{"role": "user", "content": message}],
            max_tokens=512,
            stream=True
        ):
            # Check if choices and delta content exist, then extract the text
            delta = response.choices[0].delta.content or ""
            response_text += delta
            yield response_text
    except Exception as e:
        print(f"❌ Chatbot error: {e}")
        yield f"❌ An error occurred while generating the response: {e}"

def user_submit(message, history, model_choice):
    # This function is not required for this simple chatbot, but kept for consistency
    # The `respond` function now handles the history directly for a more robust streaming experience
    return "", ""

# Gradio UI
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
        
        # NOTE: Removed type="messages" to avoid compatibility issues with the old `user_submit` logic
        chatbot = gr.Chatbot(height=400, show_label=False)
        
        with gr.Row():
            msg = gr.Textbox(
                label="Your message", 
                placeholder="Ask about fraud patterns, transaction analysis, etc...",
                scale=4
            )
            # Corrected the value to match the model ID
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
    msg.submit(user_submit, [msg, chatbot, model_choice], [msg, chatbot]) \
       .then(respond, [msg, chatbot, model_choice], chatbot)
    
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