from __future__ import annotations

from pathlib import Path

import pandas as pd

from agents.kyc_identity.model import predict
from agents.kyc_identity.schema import KycIdentityOutput


ROOT_DIR = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT_DIR / "data" / "kyc_identity_test.csv"


def test_kyc_identity_metrics_and_schema() -> None:
    dataset = pd.read_csv(TEST_PATH)
    actual = dataset["is_anomaly"].astype(int).tolist()
    predicted = []

    for row in dataset.drop(columns=["is_anomaly"]).to_dict(orient="records"):
        payload = KycIdentityOutput.model_validate(predict(row))
        predicted.append(int(payload.verdict != "PASS"))

    positives = sum(actual)
    negatives = len(actual) - positives
    true_positive = sum(1 for truth, pred in zip(actual, predicted, strict=True) if truth == 1 and pred == 1)
    false_positive = sum(1 for truth, pred in zip(actual, predicted, strict=True) if truth == 0 and pred == 1)

    recall = true_positive / positives
    false_positive_rate = false_positive / negatives

    assert recall >= 0.80
    assert false_positive_rate <= 0.15


def test_kyc_reject_case() -> None:
    risky = {
        "application_id": "manual-kyc-001",
        "id_document_age_days": 2,
        "address_match_score": 0.1,
        "name_vs_id_match_score": 0.2,
        "selfie_liveness_score": 0.1,
        "num_accounts_same_address": 5,
        "phone_age_days": 3,
        "email_domain_risk": 2,
        "ip_country_vs_id_country_match": False,
        "velocity_applications_7d": 10,
    }

    payload = KycIdentityOutput.model_validate(predict(risky))
    assert payload.verdict == "REJECT"
