import gradio as gr
import pandas as pd
import re
import numpy as np
from datetime import datetime, timedelta
from huggingface_hub import InferenceClient
import io
import base64

# -------------------------
# HF Inference Client Setup
# -------------------------
HF_TOKEN = "YOUR_HF_TOKEN"  # Replace with your actual token
client = InferenceClient(token=HF_TOKEN)

DEFAULT_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"
QWEN_MODEL_ID = "Qwen/Qwen2.5-Coder-32B-Instruct"

# -------------------------
# Utility Functions
# -------------------------
def generate_summary(prompt, model_id=DEFAULT_MODEL_ID):
    """Generate AI-powered analysis summary using HuggingFace models"""
    try:
        response = client.text_generation(
            model=model_id,
            inputs=prompt,
            max_new_tokens=500,
            temperature=0.7,
            do_sample=True
        )
        return response
    except Exception as e:
        return f"⚠️ Error generating AI summary: {str(e)}"

def create_download_link(df, filename):
    """Create downloadable CSV from DataFrame"""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f'<a href="data:file/csv;base64,{b64}" download="{filename}">📥 Download {filename}</a>'

# -------------------------
# 1. Transaction Fraud (Enhanced from original)
# -------------------------
def process_transaction_file(file):
    """Process transaction data for fraud detection"""
    try:
        df = pd.read_csv(file.name)
        
        # Enhanced fraud detection rules
        suspicious_conditions = (
            (df['amount'] > 10000) |  # Large transactions
            (df['amount'] < 0) |      # Negative amounts
            (df.get('merchant_category', '') == 'HIGH_RISK') |  # High-risk merchants
            (df.groupby('customer_id')['amount'].transform('sum') > 50000)  # Daily limits
        )
        
        suspicious = df[suspicious_conditions].copy()
        suspicious['risk_reason'] = suspicious.apply(lambda x: 
            'Large Amount' if x['amount'] > 10000 else
            'Negative Amount' if x['amount'] < 0 else
            'High Risk Merchant' if x.get('merchant_category') == 'HIGH_RISK' else
            'Daily Limit Exceeded', axis=1)
        
        # AI Analysis
        prompt = f"""You are a financial fraud analyst. Analyze these suspicious transactions:

Transaction Data Sample:
{df.head(10).to_string()}

Suspicious Transactions Found: {len(suspicious)}
Key Patterns: Large amounts, negative values, high-risk merchants

Provide a detailed risk assessment and recommended actions."""

        summary = generate_summary(prompt)
        
        return suspicious, summary, f"Found {len(suspicious)} suspicious transactions out of {len(df)} total"
        
    except Exception as e:
        return pd.DataFrame(), f"Error processing file: {str(e)}", ""

# -------------------------
# 2. KYC Fraud Analysis
# -------------------------
def process_kyc_file(file):
    """Process KYC data for identity fraud detection"""
    try:
        df = pd.read_csv(file.name)
        flagged_records = []
        
        # Check for duplicate emails
        duplicate_emails = df[df.duplicated('email', keep=False)]
        if not duplicate_emails.empty:
            duplicate_emails = duplicate_emails.copy()
            duplicate_emails['flag_reason'] = 'Duplicate Email'
            flagged_records.append(duplicate_emails)
        
        # Check for duplicate phone numbers
        if 'phone' in df.columns:
            duplicate_phones = df[df.duplicated('phone', keep=False)]
            if not duplicate_phones.empty:
                duplicate_phones = duplicate_phones.copy()
                duplicate_phones['flag_reason'] = 'Duplicate Phone'
                flagged_records.append(duplicate_phones)
        
        # Check for invalid DOB patterns
        if 'dob' in df.columns:
            # Flag future dates or unrealistic ages
            try:
                df['dob_parsed'] = pd.to_datetime(df['dob'], errors='coerce')
                invalid_dob = df[
                    (df['dob_parsed'].isna()) |  # Invalid date format
                    (df['dob_parsed'] > datetime.now()) |  # Future dates
                    (df['dob_parsed'] < datetime.now() - timedelta(days=365*120))  # Age > 120
                ].copy()
                if not invalid_dob.empty:
                    invalid_dob['flag_reason'] = 'Invalid DOB'
                    flagged_records.append(invalid_dob)
            except:
                pass
        
        # Check for suspicious name patterns
        if 'name' in df.columns:
            suspicious_names = df[
                df['name'].str.contains(r'^[A-Z]+$', na=False) |  # All caps
                df['name'].str.contains(r'\d', na=False) |  # Contains numbers
                (df['name'].str.len() < 3)  # Too short
            ].copy()
            if not suspicious_names.empty:
                suspicious_names['flag_reason'] = 'Suspicious Name Pattern'
                flagged_records.append(suspicious_names)
        
        # Combine all flagged records
        if flagged_records:
            flagged_df = pd.concat(flagged_records, ignore_index=True)
            flagged_df = flagged_df.drop_duplicates()
        else:
            flagged_df = pd.DataFrame()
        
        # AI Analysis
        prompt = f"""You are a KYC fraud analyst. Review these customer identity records for potential fraud:

Total Records: {len(df)}
Flagged Records: {len(flagged_df)}

Sample Data:
{df.head(10).to_string()}

Flagged Issues:
{flagged_df[['flag_reason']].value_counts().to_string() if not flagged_df.empty else 'No issues found'}

Identify patterns of synthetic identities, duplicate accounts, or data quality issues. Recommend verification steps."""

        summary = generate_summary(prompt)
        
        return flagged_df, summary, f"Flagged {len(flagged_df)} suspicious KYC records out of {len(df)} total"
        
    except Exception as e:
        return pd.DataFrame(), f"Error processing KYC file: {str(e)}", ""

# -------------------------
# 3. Sanctions Check
# -------------------------
def process_sanctions_file(file, sanctions_file=None):
    """Process customer data against sanctions/PEP lists"""
    try:
        df = pd.read_csv(file.name)
        
        # Default sanctions list (you can replace with actual data)
        default_sanctions = [
            "John Doe", "Jane Smith", "Muhammad Ali", "Vladimir Putin", 
            "Kim Jong Un", "Alexander Petrov", "Maria Gonzalez"
        ]
        
        if sanctions_file:
            try:
                sanctions_df = pd.read_csv(sanctions_file.name)
                sanctions_list = sanctions_df['name'].str.lower().tolist()
            except:
                sanctions_list = [name.lower() for name in default_sanctions]
        else:
            sanctions_list = [name.lower() for name in default_sanctions]
        
        # Exact match check
        exact_matches = df[df['name'].str.lower().isin(sanctions_list)].copy()
        
        # Fuzzy match check (simple implementation)
        fuzzy_matches = []
        for idx, row in df.iterrows():
            customer_name = str(row['name']).lower()
            for sanction_name in sanctions_list:
                # Simple similarity check (can be enhanced with fuzzy matching libraries)
                if len(set(customer_name.split()) & set(sanction_name.split())) >= 2:
                    fuzzy_matches.append(idx)
                    break
        
        fuzzy_df = df.loc[fuzzy_matches].copy() if fuzzy_matches else pd.DataFrame()
        
        # Combine results
        flagged_customers = pd.concat([exact_matches, fuzzy_df]).drop_duplicates()
        
        if not flagged_customers.empty:
            flagged_customers['match_type'] = 'Exact Match'
            flagged_customers.loc[fuzzy_df.index, 'match_type'] = 'Fuzzy Match'
        
        # AI Analysis
        prompt = f"""You are a compliance officer conducting sanctions screening. Review these results:

Total Customers Screened: {len(df)}
Potential Matches Found: {len(flagged_customers)}

Customer Sample:
{df.head(5).to_string()}

Flagged Customers:
{flagged_customers.to_string() if not flagged_customers.empty else 'No matches found'}

Assess the risk level and recommend enhanced due diligence procedures for flagged customers."""

        summary = generate_summary(prompt)
        
        return flagged_customers, summary, f"Found {len(flagged_customers)} potential sanctions matches out of {len(df)} customers screened"
        
    except Exception as e:
        return pd.DataFrame(), f"Error processing sanctions check: {str(e)}", ""

# -------------------------
# 4. Credit Risk Analysis
# -------------------------
def process_credit_file(file):
    """Process credit data for risk assessment"""
    try:
        df = pd.read_csv(file.name)
        
        # Credit risk scoring rules
        high_risk_conditions = []
        risk_reasons = []
        
        # Rule 1: Low credit score
        if 'credit_score' in df.columns:
            low_score = df['credit_score'] < 600
            high_risk_conditions.append(low_score)
            risk_reasons.append('Low Credit Score')
        
        # Rule 2: High utilization rate
        if 'utilization_rate' in df.columns:
            high_util = df['utilization_rate'] > 0.8
            high_risk_conditions.append(high_util)
            risk_reasons.append('High Utilization')
        
        # Rule 3: High debt-to-income ratio
        if 'debt_to_income' in df.columns:
            high_dti = df['debt_to_income'] > 0.4
            high_risk_conditions.append(high_dti)
            risk_reasons.append('High Debt-to-Income')
        
        # Rule 4: Recent defaults
        if 'recent_defaults' in df.columns:
            has_defaults = df['recent_defaults'] > 0
            high_risk_conditions.append(has_defaults)
            risk_reasons.append('Recent Defaults')
        
        # Rule 5: Low income
        if 'income' in df.columns:
            low_income = df['income'] < 30000
            high_risk_conditions.append(low_income)
            risk_reasons.append('Low Income')
        
        # Combine risk conditions
        if high_risk_conditions:
            risk_mask = pd.concat(high_risk_conditions, axis=1).any(axis=1)
            risky_customers = df[risk_mask].copy()
            
            # Add risk scoring
            risky_customers['risk_score'] = 0
            for i, condition in enumerate(high_risk_conditions):
                risky_customers.loc[condition, 'risk_score'] += 1
            
            risky_customers['risk_level'] = risky_customers['risk_score'].apply(
                lambda x: 'High' if x >= 3 else 'Medium' if x >= 2 else 'Low'
            )
        else:
            risky_customers = pd.DataFrame()
        
        # AI Analysis
        prompt = f"""You are a credit risk analyst. Assess these customer credit profiles:

Total Customers: {len(df)}
High-Risk Customers: {len(risky_customers)}

Sample Data:
{df.head(10).to_string()}

Risk Distribution:
{risky_customers['risk_level'].value_counts().to_string() if not risky_customers.empty else 'No high-risk customers identified'}

Provide risk assessment insights and recommend credit policies or monitoring actions."""

        summary = generate_summary(prompt)
        
        return risky_customers, summary, f"Identified {len(risky_customers)} high-risk customers out of {len(df)} total"
        
    except Exception as e:
        return pd.DataFrame(), f"Error processing credit risk file: {str(e)}", ""

# -------------------------
# 5. Chatbot (Enhanced)
# -------------------------
def chatbot_respond(message, history, model_choice):
    """Enhanced chatbot for fraud and risk analysis queries"""
    # Build conversation context
    conversation = ""
    for msg, response in history:
        conversation += f"User: {msg}\nAssistant: {response}\n\n"
    
    prompt = f"""You are an expert fraud analyst and risk management consultant. Help users with:
- Transaction fraud detection
- KYC/Identity verification
- Sanctions screening
- Credit risk assessment
- Regulatory compliance
- Financial crime prevention

Previous conversation:
{conversation}

User: {message}
Assistant:"""

    try:
        response = generate_summary(prompt, model_id=model_choice)
        history.append((message, response))
        return history, ""
    except Exception as e:
        error_response = f"I apologize, but I encountered an error: {str(e)}"
        history.append((message, error_response))
        return history, ""

# -------------------------
# Front Page Navigation Functions
# -------------------------
def show_overview():
    return gr.update(visible=True), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)

def show_transaction_fraud():
    return gr.update(visible=False), gr.update(visible=True), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)

def show_kyc_analysis():
    return gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)

def show_sanctions_check():
    return gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), gr.update(visible=False), gr.update(visible=False)

def show_credit_risk():
    return gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), gr.update(visible=False)

def show_ai_consultant():
    return gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=True)

# -------------------------
# Gradio Interface
# -------------------------
with gr.Blocks(theme=gr.themes.Soft(), title="🛡️ Fraud Detector Analyst") as demo:
    
    # Overview/Front Page
    with gr.Column(visible=True) as overview_section:
        gr.Markdown("""
        # 🛡️ Fraud Detector Analyst
        ## Multi-Module Risk Intelligence Platform
        
        Welcome to the comprehensive fraud detection and risk management platform powered by AI. 
        Choose a module below to get started with your risk analysis.
        """)
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 🔍 Detection Modules")
                
                transaction_btn = gr.Button(
                    "📊 Transaction Fraud Detection",
                    size="lg",
                    variant="primary"
                )
                gr.Markdown("*Detect suspicious transaction patterns and anomalies*")
                
                kyc_btn = gr.Button(
                    "🆔 KYC Identity Fraud Analysis", 
                    size="lg",
                    variant="primary"
                )
                gr.Markdown("*Identify duplicate accounts and synthetic identities*")
                
                sanctions_btn = gr.Button(
                    "🌍 Sanctions & PEP Screening",
                    size="lg", 
                    variant="primary"
                )
                gr.Markdown("*Screen customers against global sanctions lists*")
                
            with gr.Column():
                gr.Markdown("### 🎯 Assessment Tools")
                
                credit_btn = gr.Button(
                    "💳 Credit Risk Assessment",
                    size="lg",
                    variant="primary"
                )
                gr.Markdown("*Evaluate credit risk and default probability*")
                
                ai_btn = gr.Button(
                    "💬 AI-Powered Risk Consultant",
                    size="lg",
                    variant="secondary"
                )
                gr.Markdown("*Get expert guidance on fraud and risk management*")
        
        gr.Markdown("""
        ---
        ### 🚀 Quick Start Guide
        1. **Choose a module** from the buttons above based on your analysis needs
        2. **Upload your CSV data** following the format requirements  
        3. **Review AI-powered insights** and flagged records
        4. **Download results** for further investigation
        
        ### 📋 Supported Data Formats
        - **Transactions**: `customer_id, amount, merchant_category, timestamp`
        - **KYC Records**: `customer_id, name, email, phone, dob, address`
        - **Customer Lists**: `customer_id, name, dob, country`
        - **Credit Profiles**: `customer_id, credit_score, utilization_rate, income`
        """)
    
    # Navigation Back Button (for all modules)
    back_btn = gr.Button("← Back to Main Menu", visible=False, variant="secondary")

    # Transaction Fraud Module
    with gr.Column(visible=False) as transaction_section:
        gr.Markdown("## 📊 Transaction Fraud Detection")
        gr.Markdown("### Upload transaction data to detect fraudulent patterns")
        with gr.Row():
            trans_file = gr.File(
                label="Upload Transaction CSV", 
                file_types=[".csv"],
                type="filepath"
            )
        
        with gr.Row():
            with gr.Column():
                trans_summary = gr.Textbox(
                    label="AI Analysis Summary", 
                    lines=8, 
                    interactive=False
                )
            with gr.Column():
                trans_stats = gr.Textbox(
                    label="Detection Statistics", 
                    lines=2, 
                    interactive=False
                )
        
        trans_results = gr.Dataframe(
            label="Suspicious Transactions",
            interactive=False
        )
        
        trans_file.upload(
            process_transaction_file, 
            inputs=[trans_file], 
            outputs=[trans_results, trans_summary, trans_stats]
        )

    # KYC Fraud Module  
    with gr.Column(visible=False) as kyc_section:
        gr.Markdown("## 🆔 KYC Identity Fraud Analysis")
        gr.Markdown("### Detect identity fraud and synthetic accounts in customer onboarding data")
        with gr.Row():
            kyc_file = gr.File(
                label="Upload KYC Customer Data CSV", 
                file_types=[".csv"],
                type="filepath"
            )
        
        with gr.Row():
            with gr.Column():
                kyc_summary = gr.Textbox(
                    label="KYC Fraud Analysis", 
                    lines=8, 
                    interactive=False
                )
            with gr.Column():
                kyc_stats = gr.Textbox(
                    label="KYC Statistics", 
                    lines=2, 
                    interactive=False
                )
        
        kyc_results = gr.Dataframe(
            label="Flagged KYC Records",
            interactive=False
        )
        
        kyc_file.upload(
            process_kyc_file, 
            inputs=[kyc_file], 
            outputs=[kyc_results, kyc_summary, kyc_stats]
        )

    # Sanctions Check Module
    with gr.Column(visible=False) as sanctions_section:
        gr.Markdown("## 🌍 Sanctions & PEP Screening") 
        gr.Markdown("### Screen customers against sanctions lists and PEP databases")
        with gr.Row():
            sanctions_customer_file = gr.File(
                label="Upload Customer List CSV", 
                file_types=[".csv"],
                type="filepath"
            )
            sanctions_list_file = gr.File(
                label="Upload Sanctions List CSV (Optional)", 
                file_types=[".csv"],
                type="filepath"
            )
        
        with gr.Row():
            with gr.Column():
                sanctions_summary = gr.Textbox(
                    label="Sanctions Screening Results", 
                    lines=8, 
                    interactive=False
                )
            with gr.Column():
                sanctions_stats = gr.Textbox(
                    label="Screening Statistics", 
                    lines=2, 
                    interactive=False
                )
        
        sanctions_results = gr.Dataframe(
            label="Flagged Customers",
            interactive=False
        )
        
        sanctions_customer_file.upload(
            lambda f1, f2: process_sanctions_file(f1, f2), 
            inputs=[sanctions_customer_file, sanctions_list_file], 
            outputs=[sanctions_results, sanctions_summary, sanctions_stats]
        )

    # Credit Risk Module
    with gr.Column(visible=False) as credit_section:
        gr.Markdown("## 💳 Credit Risk Assessment")
        gr.Markdown("### Assess credit risk and default probability for loan applicants")
        with gr.Row():
            credit_file = gr.File(
                label="Upload Credit Profile CSV", 
                file_types=[".csv"],
                type="filepath"
            )
        
        with gr.Row():
            with gr.Column():
                credit_summary = gr.Textbox(
                    label="Credit Risk Analysis", 
                    lines=8, 
                    interactive=False
                )
            with gr.Column():
                credit_stats = gr.Textbox(
                    label="Risk Statistics", 
                    lines=2, 
                    interactive=False
                )
        
        credit_results = gr.Dataframe(
            label="High-Risk Customers",
            interactive=False
        )
        
        credit_file.upload(
            process_credit_file, 
            inputs=[credit_file], 
            outputs=[credit_results, credit_summary, credit_stats]
        )

    # AI Consultant Module
    with gr.Column(visible=False) as ai_section:
        gr.Markdown("## 💬 AI-Powered Risk Consultant")
        gr.Markdown("### Chat with our AI expert about fraud detection and risk management")
        
        model_choice = gr.Dropdown(
            choices=[DEFAULT_MODEL_ID, QWEN_MODEL_ID],
            label="Choose AI Model",
            value=DEFAULT_MODEL_ID,
            info="Select the language model for analysis"
        )
        
        chatbot = gr.Chatbot(
            label="Risk Management Consultant",
            height=500
        )
        
        with gr.Row():
            msg = gr.Textbox(
                label="Ask about fraud detection, risk assessment, compliance...",
                placeholder="e.g., How can I improve my transaction fraud detection?",
                scale=4
            )
            submit_btn = gr.Button("Send", scale=1, variant="primary")
        
        # Handle both enter key and button click
        msg.submit(
            chatbot_respond, 
            inputs=[msg, chatbot, model_choice], 
            outputs=[chatbot, msg]
        )
        submit_btn.click(
            chatbot_respond, 
            inputs=[msg, chatbot, model_choice], 
            outputs=[chatbot, msg]
        )

    # Button Event Handlers
    transaction_btn.click(
        show_transaction_fraud,
        outputs=[overview_section, transaction_section, kyc_section, sanctions_section, credit_section, ai_section]
    )
    transaction_btn.click(lambda: gr.update(visible=True), outputs=[back_btn])
    
    kyc_btn.click(
        show_kyc_analysis,
        outputs=[overview_section, transaction_section, kyc_section, sanctions_section, credit_section, ai_section]
    )
    kyc_btn.click(lambda: gr.update(visible=True), outputs=[back_btn])
    
    sanctions_btn.click(
        show_sanctions_check,
        outputs=[overview_section, transaction_section, kyc_section, sanctions_section, credit_section, ai_section]
    )
    sanctions_btn.click(lambda: gr.update(visible=True), outputs=[back_btn])
    
    credit_btn.click(
        show_credit_risk,
        outputs=[overview_section, transaction_section, kyc_section, sanctions_section, credit_section, ai_section]
    )
    credit_btn.click(lambda: gr.update(visible=True), outputs=[back_btn])
    
    ai_btn.click(
        show_ai_consultant,
        outputs=[overview_section, transaction_section, kyc_section, sanctions_section, credit_section, ai_section]
    )
    ai_btn.click(lambda: gr.update(visible=True), outputs=[back_btn])
    
    # Back button handler
    back_btn.click(
        show_overview,
        outputs=[overview_section, transaction_section, kyc_section, sanctions_section, credit_section, ai_section]
    )
    back_btn.click(lambda: gr.update(visible=False), outputs=[back_btn])
    # Footer (visible on all pages)
    with gr.Row():
        gr.Markdown("""
        ---
        **⚠️ Disclaimer:** This tool is for demonstration purposes. Always validate results with domain experts and comply with relevant regulations.
        """)

if __name__ == "__main__":
    demo.launch(
        share=True,
        server_name="0.0.0.0",
        server_port=7860
    )