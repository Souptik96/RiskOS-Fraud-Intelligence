from __future__ import annotations

import statistics
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_score, recall_score

from agents.transaction_fraud.model import predict
from agents.transaction_fraud.schema import TransactionFraudOutput


ROOT_DIR = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT_DIR / "data" / "transaction_fraud_test.csv"


def test_transaction_fraud_metrics_and_schema() -> None:
    dataset = pd.read_csv(TEST_PATH)
    actual = dataset["is_fraud"].astype(int).tolist()
    predicted = []
    latencies = []

    for row in dataset.drop(columns=["is_fraud"]).to_dict(orient="records"):
        payload = predict(row)
        validated = TransactionFraudOutput.model_validate(payload)
        predicted.append(int(validated.fraud_score >= validated.threshold_used))
        latencies.append(validated.latency_ms)

    recall = recall_score(actual, predicted, zero_division=0)
    precision = precision_score(actual, predicted, zero_division=0)

    assert recall >= 0.88
    assert precision >= 0.70
    assert statistics.mean(latencies) < 200


def test_transaction_fraud_drift_behavior() -> None:
    normal_input = {
        "transaction_id": "txn-normal-001",
        "amount": 92.0,
        "hour_of_day": 11,
        "is_international": False,
        "merchant_category": "grocery",
        "transaction_velocity_1h": 1,
        "amount_vs_avg_ratio": 1.1,
        "is_new_device": False,
        "distance_from_home_km": 12.0,
        "failed_attempts_before": 0,
        "account_age_days": 480,
    }
    ood_input = {
        "transaction_id": "txn-ood-001",
        "amount": 999999.0,
        "hour_of_day": 3,
        "is_international": True,
        "merchant_category": "electronics",
        "transaction_velocity_1h": 100,
        "amount_vs_avg_ratio": 18.0,
        "is_new_device": True,
        "distance_from_home_km": 9500.0,
        "failed_attempts_before": 3,
        "account_age_days": 1,
    }

    normal_result = TransactionFraudOutput.model_validate(predict(normal_input))
    ood_result = TransactionFraudOutput.model_validate(predict(ood_input))

    assert normal_result.drift_flag is False
    assert ood_result.drift_flag is True
