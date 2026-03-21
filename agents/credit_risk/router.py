from __future__ import annotations

from fastapi import APIRouter

from agents.common import APP_VERSION, schema_fields
from agents.credit_risk.model import MODEL_INFO, predict
from agents.credit_risk.schema import AgentHealth, CreditRiskInput, CreditRiskOutput


router = APIRouter(tags=["credit_risk"])


@router.post("/predict", response_model=CreditRiskOutput)
def predict_route(payload: CreditRiskInput) -> dict[str, object]:
    return predict(payload.model_dump())


@router.get("/health", response_model=AgentHealth)
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "agent": "credit",
        "model_version": MODEL_INFO.get("version", APP_VERSION),
    }


@router.get("/schema")
def schema() -> dict[str, object]:
    return {"fields": schema_fields(CreditRiskInput)}
