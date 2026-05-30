from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from agents.kyc_identity.model import predict as predict_kyc
from agents.sanctions_pep.matcher import screen as screen_sanctions
from agents.transaction_fraud.model import predict as predict_fraud
from data.mock_alerts import get_alert_profile


LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_API_URL = os.getenv("LLM_API_URL", "https://api.openai.com/v1/chat/completions")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4.1-mini")

SYSTEM_PROMPT = (
    "You are an L2 AML Compliance Investigator. You receive aggregated risk signals "
    "from multiple detection systems (transaction fraud scoring, KYC anomaly detection, "
    "and sanctions/PEP screening). Your task is to evaluate the entity holistically, "
    "identify applicable financial crime typologies, and draft a Suspicious Activity "
    "Report (SAR) narrative.\n\n"
    "You MUST respond with a valid JSON object containing exactly these keys:\n"
    '- "chain_of_thought": A detailed step-by-step reasoning string evaluating each '
    "risk dimension and how they interact.\n"
    '- "confidence_score": An integer from 0 to 100 indicating overall suspicion.\n'
    '- "typologies": A list of applicable typology strings (e.g. "Structuring", '
    '"PEP Risk", "Sanctions Evasion", "Account Takeover", "Smurfing").\n'
    '- "sar_draft": A professional SAR narrative paragraph ready for compliance review.\n\n'
    "Respond ONLY with the JSON object. No markdown fencing, no commentary."
)


def _build_investigation_prompt(
    alert_id: str,
    fraud_result: dict[str, Any],
    kyc_result: dict[str, Any],
    sanctions_result: dict[str, Any],
) -> str:
    return (
        f"Alert Case: {alert_id}\n\n"
        f"=== TRANSACTION FRAUD ANALYSIS ===\n"
        f"Fraud Score: {fraud_result.get('fraud_score', 'N/A')}\n"
        f"Verdict: {fraud_result.get('verdict', 'N/A')}\n"
        f"Top Features: {json.dumps(fraud_result.get('top_features', []), indent=2)}\n"
        f"Drift Flag: {fraud_result.get('drift_flag', False)}\n\n"
        f"=== KYC IDENTITY ANALYSIS ===\n"
        f"Anomaly Score: {kyc_result.get('anomaly_score', 'N/A')}\n"
        f"Verdict: {kyc_result.get('verdict', 'N/A')}\n"
        f"Flagged Signals: {json.dumps(kyc_result.get('flagged_signals', []))}\n\n"
        f"=== SANCTIONS & PEP SCREENING ===\n"
        f"Match Found: {sanctions_result.get('match_found', False)}\n"
        f"Best Match: {json.dumps(sanctions_result.get('best_match', {}), indent=2)}\n"
        f"Total Matches: {len(sanctions_result.get('all_matches', []))}\n\n"
        f"Based on the above aggregated signals, produce your structured analysis."
    )


def _ask_llm(prompt: str) -> dict[str, Any]:
    """Send the aggregated findings to the LLM and parse the JSON response."""
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
    }
    headers = {"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"}
    with httpx.Client(timeout=30.0) as client:
        response = client.post(LLM_API_URL, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
    raw_content = data["choices"][0]["message"]["content"].strip()
    # Strip markdown fencing if the LLM wraps it despite instructions
    if raw_content.startswith("```"):
        lines = raw_content.split("\n")
        lines = [line for line in lines if not line.strip().startswith("```")]
        raw_content = "\n".join(lines)
    return json.loads(raw_content)


def _static_fallback(
    alert_id: str,
    fraud_result: dict[str, Any],
    kyc_result: dict[str, Any],
    sanctions_result: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic fallback when no LLM key is available or the call fails."""
    fraud_score = float(fraud_result.get("fraud_score", 0.0))
    fraud_verdict = str(fraud_result.get("verdict", "SAFE"))
    kyc_verdict = str(kyc_result.get("verdict", "PASS"))
    kyc_signals = kyc_result.get("flagged_signals", [])
    anomaly_score = float(kyc_result.get("anomaly_score", 0.0))
    match_found = bool(sanctions_result.get("match_found", False))
    best_match = sanctions_result.get("best_match", {})
    sanctions_risk = str(best_match.get("risk_level", "CLEAR"))

    # --- Confidence score from weighted risk signals ---
    confidence = 0
    if fraud_verdict == "FRAUD":
        confidence += 40
    elif fraud_verdict == "REVIEW":
        confidence += 20
    if kyc_verdict in {"FLAG", "REJECT"}:
        confidence += 20 + min(len(kyc_signals) * 3, 15)
    if match_found:
        if sanctions_risk == "HIGH":
            confidence += 35
        elif sanctions_risk == "MEDIUM":
            confidence += 20
        else:
            confidence += 10
    confidence = min(confidence, 100)

    # --- Typologies ---
    typologies: list[str] = []
    if fraud_verdict == "FRAUD" and fraud_score >= 0.7:
        typologies.append("Structuring")
    if fraud_verdict == "FRAUD" and fraud_result.get("drift_flag"):
        typologies.append("Anomalous Behavior")
    if kyc_verdict in {"FLAG", "REJECT"}:
        typologies.append("Identity Risk")
    if match_found and sanctions_risk in {"HIGH", "MEDIUM"}:
        typologies.append("PEP Risk")
    if match_found and sanctions_risk == "HIGH":
        typologies.append("Sanctions Exposure")
    if not typologies:
        typologies.append("No Significant Typology Identified")

    # --- Chain of thought ---
    cot_lines = [
        f"Investigation of {alert_id}:",
        "",
        f"1. Transaction Fraud Analysis: Score={fraud_score:.4f}, Verdict={fraud_verdict}.",
    ]
    top_features = fraud_result.get("top_features", [])
    if top_features:
        top_names = [f.get("feature", "?") for f in top_features[:3]]
        cot_lines.append(f"   Key contributing features: {', '.join(top_names)}.")
    cot_lines.append("")
    cot_lines.append(
        f"2. KYC Identity Analysis: Anomaly Score={anomaly_score:.4f}, Verdict={kyc_verdict}."
    )
    if kyc_signals:
        cot_lines.append(f"   Flagged signals: {', '.join(kyc_signals)}.")
    else:
        cot_lines.append("   No anomalous identity signals detected.")
    cot_lines.append("")
    cot_lines.append(
        f"3. Sanctions/PEP Screening: Match Found={match_found}, Risk Level={sanctions_risk}."
    )
    if match_found:
        matched_name = best_match.get("matched_name", "Unknown")
        cot_lines.append(f"   Closest match: {matched_name}.")
    else:
        cot_lines.append("   No sanctions or PEP hits identified.")
    cot_lines.append("")
    cot_lines.append(
        f"4. Overall Assessment: Confidence={confidence}/100. "
        f"Identified typologies: {', '.join(typologies)}."
    )
    chain_of_thought = "\n".join(cot_lines)

    # --- SAR draft ---
    sar_lines = [
        f"SUSPICIOUS ACTIVITY REPORT — {alert_id}",
        "",
        "This report summarizes automated findings from the RiskOS Fraud Intelligence Suite.",
        "",
        f"The subject entity was evaluated across three risk dimensions. "
        f"Transaction fraud analysis returned a score of {fraud_score:.4f} "
        f"with a verdict of {fraud_verdict}. ",
    ]
    if fraud_verdict in {"FRAUD", "REVIEW"}:
        sar_lines.append(
            "Elevated transaction risk was observed, indicating potential structuring "
            "or unauthorized activity patterns."
        )
    sar_lines.append("")
    sar_lines.append(
        f"KYC identity verification returned a verdict of {kyc_verdict} "
        f"with an anomaly score of {anomaly_score:.4f}."
    )
    if kyc_signals:
        sar_lines.append(
            f"The following identity risk signals were flagged: {', '.join(kyc_signals)}."
        )
    sar_lines.append("")
    if match_found:
        matched_name = best_match.get("matched_name", "Unknown")
        risk_type = best_match.get("risk_type", "UNKNOWN")
        sar_lines.append(
            f"Sanctions/PEP screening identified a {sanctions_risk}-risk match "
            f"against '{matched_name}' (type: {risk_type}). Enhanced due diligence "
            "is recommended."
        )
    else:
        sar_lines.append(
            "Sanctions/PEP screening returned no significant matches."
        )
    sar_lines.append("")
    sar_lines.append(
        f"Overall confidence in suspicious activity: {confidence}/100. "
        f"Typologies: {', '.join(typologies)}."
    )
    sar_lines.append("")
    sar_lines.append(
        "This draft was auto-generated by the RiskOS Investigative Agent. "
        "A compliance officer must review, edit, and approve before filing."
    )
    sar_draft = "\n".join(sar_lines)

    return {
        "chain_of_thought": chain_of_thought,
        "confidence_score": confidence,
        "typologies": typologies,
        "sar_draft": sar_draft,
    }


def run_investigation(alert_id: str) -> dict[str, Any]:
    """Execute a full investigation workflow for a given alert case ID."""
    started = time.perf_counter()

    # Step A: Fetch profile
    profile = get_alert_profile(alert_id)

    # Step B: Execute local model predictions
    fraud_result = predict_fraud(profile["transaction_fraud"])
    kyc_result = predict_kyc(profile["kyc_identity"])
    sanctions_result = screen_sanctions(profile["sanctions_pep"])

    # Step C: Aggregate model outputs
    model_scores = {
        "fraud": fraud_result,
        "kyc": kyc_result,
        "sanctions": sanctions_result,
    }

    # Step D: LLM analysis (or static fallback)
    analysis: dict[str, Any]
    if LLM_API_KEY:
        try:
            prompt = _build_investigation_prompt(alert_id, fraud_result, kyc_result, sanctions_result)
            analysis = _ask_llm(prompt)
            # Enforce required keys and types even from LLM
            analysis.setdefault("chain_of_thought", "")
            analysis.setdefault("confidence_score", 0)
            analysis.setdefault("typologies", [])
            analysis.setdefault("sar_draft", "")
            analysis["confidence_score"] = int(analysis["confidence_score"])
            analysis["typologies"] = [str(t) for t in analysis["typologies"]]
            analysis["chain_of_thought"] = str(analysis["chain_of_thought"])
            analysis["sar_draft"] = str(analysis["sar_draft"])
        except Exception:
            analysis = _static_fallback(alert_id, fraud_result, kyc_result, sanctions_result)
    else:
        analysis = _static_fallback(alert_id, fraud_result, kyc_result, sanctions_result)

    latency_ms = int(round((time.perf_counter() - started) * 1000))

    # Step E: Final output
    return {
        "alert_id": alert_id,
        "profile": profile,
        "model_scores": model_scores,
        "analysis": analysis,
        "latency_ms": latency_ms,
    }
