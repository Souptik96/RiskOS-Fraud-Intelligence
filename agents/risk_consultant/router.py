from __future__ import annotations

from fastapi import APIRouter

from agents.common import APP_VERSION, schema_fields
from agents.risk_consultant.consultant import MODEL_INFO, ask
from agents.risk_consultant.schema import AgentHealth, RiskConsultantInput, RiskConsultantOutput


router = APIRouter(tags=["risk_consultant"])


@router.post("/ask", response_model=RiskConsultantOutput)
def ask_route(payload: RiskConsultantInput) -> dict[str, object]:
    return ask(payload.model_dump())


@router.get("/health", response_model=AgentHealth)
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "agent": "consultant",
        "model_version": MODEL_INFO.get("version", APP_VERSION),
    }


@router.get("/schema")
def schema() -> dict[str, object]:
    return {"fields": schema_fields(RiskConsultantInput)}
