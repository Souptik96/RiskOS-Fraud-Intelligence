from __future__ import annotations

import os
import time
from typing import Any

import httpx
from rapidfuzz import fuzz

from agents.common import APP_VERSION, load_metadata
from agents.risk_consultant.schema import RiskConsultantInput


MODEL_INFO = load_metadata().get("models", {}).get("risk_consultant", {"version": APP_VERSION})
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_API_URL = os.getenv("LLM_API_URL", "https://api.openai.com/v1/chat/completions")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4.1-mini")
SYSTEM_PROMPT = (
    "You are an expert fraud and risk analyst. Answer questions about fraud patterns, "
    "risk signals, compliance requirements, and best practices. Be concise. Do not make "
    "up regulations. When uncertain, say so."
)

FAQ_RESPONSES = {
    "What are the top 5 signals of synthetic identity fraud?": "Watch for mismatched identity attributes, very new phone or email age, repeated applications from the same address, weak selfie liveness, and low address or name match scores.",
    "How do I reduce false positives in transaction fraud detection?": "Use layered thresholds, device reputation, customer baselines, merchant context, and review queues instead of binary declines for every medium-risk event.",
    "What is the difference between PEP screening and sanctions screening?": "Sanctions screening checks whether a party appears on a prohibited or restricted list. PEP screening identifies politically exposed persons who require enhanced due diligence, but are not automatically prohibited.",
    "What velocity rules are most effective for card fraud?": "Track transaction count per hour, failed attempts before success, burst spending across merchants, and sudden international activity from a new device.",
    "What KYC checks are required under FATF guidelines?": "At a high level FATF expects customer identification, beneficial ownership checks, ongoing monitoring, and a risk-based approach. Exact legal requirements depend on the jurisdiction.",
    "How do round-number transactions relate to fraud?": "Round-number spending can be a signal when it appears alongside unusual hours, new devices, or high velocity because fraudsters often test or cash out in predictable increments.",
    "Why are new devices risky in fraud models?": "A new device can indicate account takeover or first-use fraud, especially when combined with high distance from home or failed login attempts.",
    "When should a payment be sent to manual review?": "Send transactions with medium scores or conflicting signals to review instead of auto-declining. This is useful when fraud probability is elevated but evidence is not conclusive.",
    "What makes wire transfers high risk?": "Wire transfers are harder to reverse, often move funds quickly, and can be used for mule activity, so they deserve stronger controls than low-risk consumer merchants.",
    "How should I set fraud thresholds?": "Start from business loss tolerance, chargeback costs, and review capacity. Then tune for recall and precision on holdout data rather than guessing a single universal threshold.",
    "What is amount-vs-average ratio?": "It compares the current transaction amount to the customer's usual spend baseline. Large positive deviations can indicate compromise or mule behavior.",
    "How do I monitor concept drift?": "Track input distributions, alert on extreme out-of-range values, compare current feature quantiles to training baselines, and review model performance over time.",
    "What signals matter most for card-not-present fraud?": "New device, international routing, odd hours, high velocity, failed attempts, and large distance from the known customer location are strong indicators.",
    "How do I reduce KYC onboarding abuse?": "Use liveness checks, document age checks, address consistency, velocity controls, and link analysis across devices, addresses, and phone numbers.",
    "What does a disposable email domain imply?": "Disposable domains increase risk because they are cheap to create and can hide repeat abuse patterns. They should raise friction, not automatically reject every case.",
    "How should collateral affect credit risk?": "Higher collateral coverage can offset some risk because the lender has recovery value. Weak or absent collateral on large unsecured loans should increase caution.",
    "Why do missed payments matter so much in default models?": "Past delinquency is one of the strongest signals of future default because it directly reflects repayment stress or unwillingness to pay.",
    "How do hard inquiries signal risk?": "A cluster of recent inquiries may indicate credit shopping or liquidity pressure, especially when paired with high utilization and weak credit scores.",
    "What is enhanced due diligence?": "Enhanced due diligence means collecting more information, validating ownership and source of funds more carefully, and increasing monitoring for higher-risk customers.",
    "How should I validate a fraud model?": "Use a held-out test set, report recall and precision, inspect false negatives, measure latency, and ensure the model behaves safely on out-of-distribution inputs.",
    "What is the difference between precision and recall?": "Precision measures how many flagged cases are actually positive. Recall measures how many real positives the model successfully catches.",
    "When is a customer high risk in credit underwriting?": "High risk usually combines low credit score, high debt-to-income, recent missed payments, heavy utilization, and low repayment stability.",
    "How should I handle false negatives in fraud?": "Investigate missed fraud cases, add the missing signals into features or rules, and prefer review thresholds in ambiguous ranges where losses are high.",
    "What are useful sanctions fuzzy-matching controls?": "Use exact match first, then calibrated token matching thresholds, alias expansion, and country context to avoid overwhelming analysts with false positives.",
    "How do I distinguish a legitimate travel purchase from fraud?": "Travel spend alone is not enough. Look for travel notices, prior merchant history, customer location patterns, and whether the device is known.",
    "What is a synthetic identity?": "A synthetic identity combines real and fake elements, such as a valid SSN with invented name or address details, to create a durable fraudulent profile.",
    "What is account takeover?": "Account takeover occurs when a fraudster gains control of an existing legitimate account and then initiates unusual activity such as password resets, device changes, or cash-out spending.",
    "Why do old or brand-new IDs matter in KYC?": "Very recent IDs may indicate last-minute document creation, while extremely old IDs can signal poor data quality or document substitution depending on context.",
    "What controls help with mule accounts?": "Monitor rapid inbound and outbound transfers, unusual counterparties, high velocity, device changes, and limited account tenure.",
    "How should I answer regulatory questions when I am uncertain?": "Say you are uncertain, cite the need for jurisdiction-specific legal review, and avoid presenting general guidance as binding regulation.",
}


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _faq_answer(question: str) -> str:
    normalized_question = _normalize(question)
    best_key = None
    best_score = -1.0
    for key in FAQ_RESPONSES:
        score = fuzz.token_sort_ratio(normalized_question, _normalize(key))
        if score > best_score:
            best_score = score
            best_key = key
    if best_key is None:
        return "I do not have a curated answer for that yet. Focus on a risk-based approach, validate assumptions with data, and consult jurisdiction-specific compliance guidance when needed."
    return FAQ_RESPONSES[best_key]


def _ask_llm(question: str) -> str:
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "temperature": 0.2,
    }
    headers = {"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"}
    with httpx.Client(timeout=20.0) as client:
        response = client.post(LLM_API_URL, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
    return data["choices"][0]["message"]["content"].strip()


def ask(input: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    question = str(input.get("question", ""))
    try:
        payload = RiskConsultantInput.model_validate(input)
        if LLM_API_KEY:
            try:
                answer = _ask_llm(payload.question)
                source = "llm"
            except Exception:
                answer = _faq_answer(payload.question)
                source = "static_faq"
        else:
            answer = _faq_answer(payload.question)
            source = "static_faq"
        return {
            "question": payload.question,
            "answer": answer,
            "source": source,
            "latency_ms": int(round((time.perf_counter() - started) * 1000)),
        }
    except Exception:
        return {
            "question": question,
            "answer": "Please provide a clear fraud or risk question.",
            "source": "static_faq",
            "latency_ms": int(round((time.perf_counter() - started) * 1000)),
        }
