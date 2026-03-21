from __future__ import annotations

from typing import Any

import pandas as pd


FEATURE_COLUMNS = [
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


def build_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    encoded = pd.DataFrame(index=frame.index)
    for column in FEATURE_COLUMNS:
        if column == "ip_country_vs_id_country_match":
            encoded[column] = frame[column].astype(bool).astype(float)
        else:
            encoded[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    return encoded[FEATURE_COLUMNS]


def flagged_signals(payload: dict[str, Any]) -> list[str]:
    signals: list[str] = []
    if int(payload["id_document_age_days"]) < 7 or int(payload["id_document_age_days"]) > 7300:
        signals.append("suspicious_document_age")
    if float(payload["address_match_score"]) < 0.30:
        signals.append("low_address_match")
    if float(payload["name_vs_id_match_score"]) < 0.50:
        signals.append("low_name_match")
    if float(payload["selfie_liveness_score"]) < 0.40:
        signals.append("low_selfie_liveness")
    if int(payload["num_accounts_same_address"]) > 3:
        signals.append("multiple_accounts_same_address")
    if int(payload["phone_age_days"]) < 14:
        signals.append("new_phone_number")
    if int(payload["email_domain_risk"]) == 2:
        signals.append("disposable_email_domain")
    if not bool(payload["ip_country_vs_id_country_match"]):
        signals.append("ip_country_mismatch")
    if int(payload["velocity_applications_7d"]) > 5:
        signals.append("high_application_velocity")
    return signals
