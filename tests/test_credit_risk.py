from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import recall_score, roc_auc_score

from agents.credit_risk.model import predict
from agents.credit_risk.schema import CreditRiskOutput


ROOT_DIR = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT_DIR / "data" / "credit_risk_test.csv"


def test_credit_risk_metrics_and_schema() -> None:
    dataset = pd.read_csv(TEST_PATH)
    actual = dataset["is_default"].astype(int).tolist()
    probabilities = []
    predicted = []

    for row in dataset.drop(columns=["is_default"]).to_dict(orient="records"):
        payload = CreditRiskOutput.model_validate(predict(row))
        probabilities.append(payload.default_probability)
        predicted.append(int(payload.default_probability >= 0.5))

    auc_roc = roc_auc_score(actual, probabilities)
    recall = recall_score(actual, predicted, zero_division=0)

    assert auc_roc >= 0.82
    assert recall >= 0.78


def test_credit_risk_grade_f_case() -> None:
    high_risk = {
        "applicant_id": "manual-f-001",
        "credit_score": 400,
        "debt_to_income_ratio": 0.9,
        "employment_months": 3,
        "num_open_accounts": 15,
        "payment_history_missed": 5,
        "loan_amount": 75000.0,
        "revolving_utilization": 0.95,
        "recent_hard_inquiries": 6,
        "collateral_value": 5000.0,
        "loan_purpose": "personal",
    }

    payload = CreditRiskOutput.model_validate(predict(high_risk))
    assert payload.risk_grade == "F"
    assert payload.recommended_action == "REJECT"
