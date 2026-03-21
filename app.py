from __future__ import annotations

import pandas as pd
import gradio as gr
import uvicorn

from agents.credit_risk.model import predict as predict_credit
from agents.kyc_identity.model import predict as predict_kyc
from agents.risk_consultant.consultant import ask as ask_consultant
from agents.sanctions_pep.matcher import screen as screen_sanctions
from agents.transaction_fraud.model import predict as predict_fraud
from api import app as fastapi_app


FRAUD_SAFE_EXAMPLE = {
    "transaction_id": "safe-001",
    "amount": 84.25,
    "hour_of_day": 14,
    "is_international": False,
    "merchant_category": "grocery",
    "transaction_velocity_1h": 1,
    "amount_vs_avg_ratio": 0.9,
    "is_new_device": False,
    "distance_from_home_km": 8.0,
    "failed_attempts_before": 0,
    "account_age_days": 720,
}
FRAUD_RISKY_EXAMPLE = {
    "transaction_id": "fraud-001",
    "amount": 9500.0,
    "hour_of_day": 3,
    "is_international": True,
    "merchant_category": "electronics",
    "transaction_velocity_1h": 8,
    "amount_vs_avg_ratio": 4.5,
    "is_new_device": True,
    "distance_from_home_km": 650.0,
    "failed_attempts_before": 2,
    "account_age_days": 15,
}
LOW_RISK_CREDIT_EXAMPLE = {
    "applicant_id": "credit-safe-001",
    "credit_score": 768,
    "debt_to_income_ratio": 0.19,
    "employment_months": 72,
    "num_open_accounts": 4,
    "payment_history_missed": 0,
    "loan_amount": 24000.0,
    "revolving_utilization": 0.24,
    "recent_hard_inquiries": 1,
    "collateral_value": 38000.0,
    "loan_purpose": "auto",
}
HIGH_RISK_CREDIT_EXAMPLE = {
    "applicant_id": "credit-risk-001",
    "credit_score": 402,
    "debt_to_income_ratio": 0.88,
    "employment_months": 4,
    "num_open_accounts": 14,
    "payment_history_missed": 5,
    "loan_amount": 68000.0,
    "revolving_utilization": 0.93,
    "recent_hard_inquiries": 5,
    "collateral_value": 6000.0,
    "loan_purpose": "personal",
}
KYC_SAFE_EXAMPLE = {
    "application_id": "kyc-safe-001",
    "id_document_age_days": 420,
    "address_match_score": 0.94,
    "name_vs_id_match_score": 0.97,
    "selfie_liveness_score": 0.96,
    "num_accounts_same_address": 1,
    "phone_age_days": 620,
    "email_domain_risk": 3,
    "ip_country_vs_id_country_match": True,
    "velocity_applications_7d": 1,
}
KYC_RISKY_EXAMPLE = {
    "application_id": "kyc-risk-001",
    "id_document_age_days": 2,
    "address_match_score": 0.12,
    "name_vs_id_match_score": 0.18,
    "selfie_liveness_score": 0.11,
    "num_accounts_same_address": 6,
    "phone_age_days": 3,
    "email_domain_risk": 2,
    "ip_country_vs_id_country_match": False,
    "velocity_applications_7d": 9,
}


def _verdict_markup(verdict: str) -> str:
    colors = {"FRAUD": "#b42318", "SAFE": "#067647", "REVIEW": "#b54708", "PASS": "#067647", "FLAG": "#b54708", "REJECT": "#b42318"}
    color = colors.get(verdict, "#101828")
    return f"<span style='font-weight:700;color:{color}'>{verdict}</span>"


def _fraud_predict(*inputs: object) -> tuple[float, str, pd.DataFrame, bool, int]:
    keys = [
        "transaction_id",
        "amount",
        "hour_of_day",
        "is_international",
        "merchant_category",
        "transaction_velocity_1h",
        "amount_vs_avg_ratio",
        "is_new_device",
        "distance_from_home_km",
        "failed_attempts_before",
        "account_age_days",
    ]
    result = predict_fraud(dict(zip(keys, inputs, strict=True)))
    return (
        result["fraud_score"],
        _verdict_markup(result["verdict"]),
        pd.DataFrame(result["top_features"]),
        result["drift_flag"],
        result["latency_ms"],
    )


def _credit_predict(*inputs: object) -> tuple[float, str, str, str]:
    keys = [
        "applicant_id",
        "credit_score",
        "debt_to_income_ratio",
        "employment_months",
        "num_open_accounts",
        "payment_history_missed",
        "loan_amount",
        "revolving_utilization",
        "recent_hard_inquiries",
        "collateral_value",
        "loan_purpose",
    ]
    result = predict_credit(dict(zip(keys, inputs, strict=True)))
    return (
        result["default_probability"],
        result["risk_grade"],
        result["recommended_action"],
        ", ".join(result["key_risk_factors"]),
    )


def _kyc_predict(*inputs: object) -> tuple[float, str, list[str]]:
    keys = [
        "application_id",
        "id_document_age_days",
        "address_match_score",
        "name_vs_id_match_score",
        "selfie_liveness_score",
        "num_accounts_same_address",
        "phone_age_days",
        "email_domain_risk",
        "ip_country_vs_id_country_match",
        "velocity_applications_7d",
    ]
    result = predict_kyc(dict(zip(keys, inputs, strict=True)))
    return (
        result["anomaly_score"],
        _verdict_markup(result["verdict"]),
        result["flagged_signals"],
    )


def _sanctions_screen(query_name: str, country: str) -> tuple[bool, dict[str, object], pd.DataFrame, str]:
    result = screen_sanctions({"query_name": query_name, "country": country or None})
    matches = pd.DataFrame(result["all_matches"])
    risk_level = result["best_match"]["risk_level"]
    return result["match_found"], result["best_match"], matches, risk_level


def _consultant_answer(question: str) -> tuple[str, str, int]:
    result = ask_consultant({"question": question})
    return result["answer"], result["source"], result["latency_ms"]


def _load_example(payload: dict[str, object], ordered_keys: list[str]) -> list[object]:
    return [payload[key] for key in ordered_keys]


with gr.Blocks(title="Fraud Intelligence Suite", theme=gr.themes.Soft()) as gradio_app:
    gr.Markdown(
        """
        # Fraud Intelligence Suite
        Five deterministic risk agents backed by FastAPI routes under `/api/v1/*`.
        """
    )

    with gr.Tab("📊 Transaction Fraud Detection"):
        fraud_keys = [
            "transaction_id",
            "amount",
            "hour_of_day",
            "is_international",
            "merchant_category",
            "transaction_velocity_1h",
            "amount_vs_avg_ratio",
            "is_new_device",
            "distance_from_home_km",
            "failed_attempts_before",
            "account_age_days",
        ]
        fraud_inputs = [
            gr.Textbox(label="transaction_id"),
            gr.Number(label="amount"),
            gr.Slider(label="hour_of_day", minimum=0, maximum=23, step=1),
            gr.Checkbox(label="is_international"),
            gr.Dropdown(label="merchant_category", choices=["electronics", "grocery", "wire_transfer", "restaurant", "travel"]),
            gr.Number(label="transaction_velocity_1h"),
            gr.Number(label="amount_vs_avg_ratio"),
            gr.Checkbox(label="is_new_device"),
            gr.Number(label="distance_from_home_km"),
            gr.Number(label="failed_attempts_before"),
            gr.Number(label="account_age_days"),
        ]
        with gr.Row():
            fraud_load_safe = gr.Button("Load Safe Example")
            fraud_load_risky = gr.Button("Load Fraud Example")
            fraud_predict_button = gr.Button("Predict", variant="primary")
        fraud_score = gr.Number(label="fraud_score")
        fraud_verdict = gr.HTML(label="verdict")
        fraud_top_features = gr.Dataframe(label="top_features", interactive=False)
        fraud_drift = gr.Checkbox(label="drift_flag")
        fraud_latency = gr.Number(label="latency_ms")

        fraud_load_safe.click(lambda: _load_example(FRAUD_SAFE_EXAMPLE, fraud_keys), outputs=fraud_inputs)
        fraud_load_risky.click(lambda: _load_example(FRAUD_RISKY_EXAMPLE, fraud_keys), outputs=fraud_inputs)
        fraud_predict_button.click(
            _fraud_predict,
            inputs=fraud_inputs,
            outputs=[fraud_score, fraud_verdict, fraud_top_features, fraud_drift, fraud_latency],
        )

    with gr.Tab("💳 Credit Risk Assessment"):
        credit_keys = [
            "applicant_id",
            "credit_score",
            "debt_to_income_ratio",
            "employment_months",
            "num_open_accounts",
            "payment_history_missed",
            "loan_amount",
            "revolving_utilization",
            "recent_hard_inquiries",
            "collateral_value",
            "loan_purpose",
        ]
        credit_inputs = [
            gr.Textbox(label="applicant_id"),
            gr.Slider(label="credit_score", minimum=300, maximum=850, step=1),
            gr.Slider(label="debt_to_income_ratio", minimum=0.0, maximum=1.0, step=0.01),
            gr.Number(label="employment_months"),
            gr.Number(label="num_open_accounts"),
            gr.Number(label="payment_history_missed"),
            gr.Number(label="loan_amount"),
            gr.Slider(label="revolving_utilization", minimum=0.0, maximum=1.0, step=0.01),
            gr.Number(label="recent_hard_inquiries"),
            gr.Number(label="collateral_value"),
            gr.Dropdown(label="loan_purpose", choices=["mortgage", "personal", "auto", "consolidation", "business"]),
        ]
        with gr.Row():
            credit_load_safe = gr.Button("Load Low-Risk Example")
            credit_load_risky = gr.Button("Load High-Risk Example")
            credit_predict_button = gr.Button("Predict", variant="primary")
        credit_probability = gr.Number(label="default_probability")
        credit_grade = gr.Textbox(label="risk_grade")
        credit_action = gr.Textbox(label="recommended_action")
        credit_factors = gr.Textbox(label="key_risk_factors")

        credit_load_safe.click(lambda: _load_example(LOW_RISK_CREDIT_EXAMPLE, credit_keys), outputs=credit_inputs)
        credit_load_risky.click(lambda: _load_example(HIGH_RISK_CREDIT_EXAMPLE, credit_keys), outputs=credit_inputs)
        credit_predict_button.click(
            _credit_predict,
            inputs=credit_inputs,
            outputs=[credit_probability, credit_grade, credit_action, credit_factors],
        )

    with gr.Tab("🆔 KYC Identity Fraud Analysis"):
        kyc_keys = [
            "application_id",
            "id_document_age_days",
            "address_match_score",
            "name_vs_id_match_score",
            "selfie_liveness_score",
            "num_accounts_same_address",
            "phone_age_days",
            "email_domain_risk",
            "ip_country_vs_id_country_match",
            "velocity_applications_7d",
        ]
        kyc_inputs = [
            gr.Textbox(label="application_id"),
            gr.Number(label="id_document_age_days"),
            gr.Slider(label="address_match_score", minimum=0.0, maximum=1.0, step=0.01),
            gr.Slider(label="name_vs_id_match_score", minimum=0.0, maximum=1.0, step=0.01),
            gr.Slider(label="selfie_liveness_score", minimum=0.0, maximum=1.0, step=0.01),
            gr.Number(label="num_accounts_same_address"),
            gr.Number(label="phone_age_days"),
            gr.Dropdown(label="email_domain_risk", choices=[1, 2, 3]),
            gr.Checkbox(label="ip_country_vs_id_country_match"),
            gr.Number(label="velocity_applications_7d"),
        ]
        with gr.Row():
            kyc_load_safe = gr.Button("Load Safe Example")
            kyc_load_risky = gr.Button("Load High-Risk Example")
            kyc_predict_button = gr.Button("Predict", variant="primary")
        kyc_score = gr.Number(label="anomaly_score")
        kyc_verdict = gr.HTML(label="verdict")
        kyc_signals = gr.JSON(label="flagged_signals")

        kyc_load_safe.click(lambda: _load_example(KYC_SAFE_EXAMPLE, kyc_keys), outputs=kyc_inputs)
        kyc_load_risky.click(lambda: _load_example(KYC_RISKY_EXAMPLE, kyc_keys), outputs=kyc_inputs)
        kyc_predict_button.click(_kyc_predict, inputs=kyc_inputs, outputs=[kyc_score, kyc_verdict, kyc_signals])

    with gr.Tab("🌍 Sanctions & PEP Screening"):
        sanctions_query = gr.Textbox(label="query_name")
        sanctions_country = gr.Textbox(label="country", placeholder="Optional country context")
        sanctions_examples = gr.Examples(
            examples=[["John Smith", ""], ["Mohammed Ali", ""], ["Mohamad Ali", ""]],
            inputs=[sanctions_query, sanctions_country],
        )
        sanctions_button = gr.Button("Screen", variant="primary")
        sanctions_found = gr.Checkbox(label="match_found")
        sanctions_best = gr.JSON(label="best_match")
        sanctions_all = gr.Dataframe(label="all_matches", interactive=False)
        sanctions_risk = gr.Textbox(label="risk_level")
        sanctions_button.click(
            _sanctions_screen,
            inputs=[sanctions_query, sanctions_country],
            outputs=[sanctions_found, sanctions_best, sanctions_all, sanctions_risk],
        )

    with gr.Tab("💬 AI-Powered Risk Consultant"):
        consultant_question = gr.Textbox(label="question", lines=4)
        gr.Examples(
            examples=[
                ["What are the top 5 signals of synthetic identity fraud?"],
                ["How do I reduce false positives in transaction fraud detection?"],
                ["What is the difference between PEP screening and sanctions screening?"],
                ["What velocity rules are most effective for card fraud?"],
                ["What KYC checks are required under FATF guidelines?"],
            ],
            inputs=[consultant_question],
        )
        consultant_button = gr.Button("Ask", variant="primary")
        consultant_answer = gr.Textbox(label="answer", lines=6)
        consultant_source = gr.Textbox(label="source")
        consultant_latency = gr.Number(label="latency_ms")
        consultant_button.click(
            _consultant_answer,
            inputs=[consultant_question],
            outputs=[consultant_answer, consultant_source, consultant_latency],
        )


app = gr.mount_gradio_app(fastapi_app, gradio_app, path="/")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
