from __future__ import annotations

from typing import Any


ALERT_PROFILES: dict[str, dict[str, Any]] = {
    "Alert-101": {
        "label": "Alert-101: Structuring",
        "transaction_fraud": {
            "transaction_id": "alert-101-txn",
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
        },
        "kyc_identity": {
            "application_id": "alert-101-kyc",
            "id_document_age_days": 5,
            "address_match_score": 0.25,
            "name_vs_id_match_score": 0.70,
            "selfie_liveness_score": 0.65,
            "num_accounts_same_address": 2,
            "phone_age_days": 10,
            "email_domain_risk": 2,
            "ip_country_vs_id_country_match": True,
            "velocity_applications_7d": 3,
        },
        "sanctions_pep": {
            "query_name": "John Smith",
            "country": "US",
        },
    },
    "Alert-102": {
        "label": "Alert-102: Sanctions/PEP",
        "transaction_fraud": {
            "transaction_id": "alert-102-txn",
            "amount": 85.0,
            "hour_of_day": 12,
            "is_international": False,
            "merchant_category": "grocery",
            "transaction_velocity_1h": 1,
            "amount_vs_avg_ratio": 0.9,
            "is_new_device": False,
            "distance_from_home_km": 5.0,
            "failed_attempts_before": 0,
            "account_age_days": 800,
        },
        "kyc_identity": {
            "application_id": "alert-102-kyc",
            "id_document_age_days": 400,
            "address_match_score": 0.96,
            "name_vs_id_match_score": 0.98,
            "selfie_liveness_score": 0.95,
            "num_accounts_same_address": 1,
            "phone_age_days": 700,
            "email_domain_risk": 3,
            "ip_country_vs_id_country_match": True,
            "velocity_applications_7d": 1,
        },
        "sanctions_pep": {
            "query_name": "Mohammed Ali",
            "country": "",
        },
    },
    "Alert-103": {
        "label": "Alert-103: False Positive",
        "transaction_fraud": {
            "transaction_id": "alert-103-txn",
            "amount": 42.0,
            "hour_of_day": 15,
            "is_international": False,
            "merchant_category": "grocery",
            "transaction_velocity_1h": 1,
            "amount_vs_avg_ratio": 0.5,
            "is_new_device": False,
            "distance_from_home_km": 3.0,
            "failed_attempts_before": 0,
            "account_age_days": 1200,
        },
        "kyc_identity": {
            "application_id": "alert-103-kyc",
            "id_document_age_days": 500,
            "address_match_score": 0.97,
            "name_vs_id_match_score": 0.99,
            "selfie_liveness_score": 0.98,
            "num_accounts_same_address": 1,
            "phone_age_days": 900,
            "email_domain_risk": 3,
            "ip_country_vs_id_country_match": True,
            "velocity_applications_7d": 1,
        },
        "sanctions_pep": {
            "query_name": "Jane Doe",
            "country": "US",
        },
    },
}


def get_alert_profile(alert_id: str) -> dict[str, Any]:
    """Return the full profile for a given alert ID, or raise KeyError."""
    return ALERT_PROFILES[alert_id]


def list_alert_ids() -> list[str]:
    """Return sorted list of available alert IDs."""
    return sorted(ALERT_PROFILES.keys())
