from __future__ import annotations

import pandas as pd


LOAN_PURPOSES = ["mortgage", "personal", "auto", "consolidation", "business"]
NUMERIC_COLUMNS = [
    "credit_score",
    "debt_to_income_ratio",
    "employment_months",
    "num_open_accounts",
    "payment_history_missed",
    "loan_amount",
    "revolving_utilization",
    "recent_hard_inquiries",
    "collateral_value",
]


def model_columns() -> list[str]:
    columns = list(NUMERIC_COLUMNS)
    for purpose in LOAN_PURPOSES:
        columns.append(f"loan_purpose__{purpose}")
    return columns


def build_feature_frame(frame: pd.DataFrame, feature_columns: list[str] | None = None) -> pd.DataFrame:
    encoded = pd.DataFrame(index=frame.index)
    for column in NUMERIC_COLUMNS:
        encoded[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    values = frame["loan_purpose"].astype(str)
    for purpose in LOAN_PURPOSES:
        encoded[f"loan_purpose__{purpose}"] = (values == purpose).astype(float)
    return encoded.reindex(columns=feature_columns or model_columns(), fill_value=0.0)


def key_risk_factors(payload: dict[str, object]) -> list[str]:
    factors: list[str] = []
    if int(payload["credit_score"]) < 580:
        factors.append("credit_score_below_580")
    if float(payload["debt_to_income_ratio"]) > 0.45:
        factors.append("high_debt_to_income_ratio")
    if int(payload["payment_history_missed"]) > 2:
        factors.append("multiple_missed_payments")
    if float(payload["revolving_utilization"]) > 0.80:
        factors.append("high_revolving_utilization")
    if int(payload["recent_hard_inquiries"]) > 3:
        factors.append("excess_recent_hard_inquiries")
    if int(payload["employment_months"]) < 6:
        factors.append("short_employment_history")
    if float(payload["collateral_value"]) < float(payload["loan_amount"]) * 0.35:
        factors.append("limited_collateral_coverage")
    if str(payload["loan_purpose"]) in {"personal", "consolidation"}:
        factors.append("higher_risk_loan_purpose")
    return factors[:5]
