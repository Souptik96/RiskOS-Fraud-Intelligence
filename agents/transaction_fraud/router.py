from __future__ import annotations

from fastapi import APIRouter

from agents.common import APP_VERSION, schema_fields
from agents.transaction_fraud.model import MODEL_INFO, predict
from agents.transaction_fraud.schema import AgentHealth, TransactionFraudInput, TransactionFraudOutput


router = APIRouter(tags=["transaction_fraud"])


@router.post("/predict", response_model=TransactionFraudOutput)
def predict_route(payload: TransactionFraudInput) -> dict[str, object]:
    return predict(payload.model_dump())


@router.get("/health", response_model=AgentHealth)
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "agent": "fraud",
        "model_version": MODEL_INFO.get("version", APP_VERSION),
    }


@router.get("/schema")
def schema() -> dict[str, object]:
    return {"fields": schema_fields(TransactionFraudInput)}
