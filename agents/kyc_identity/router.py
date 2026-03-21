from __future__ import annotations

from fastapi import APIRouter

from agents.common import APP_VERSION, schema_fields
from agents.kyc_identity.model import MODEL_INFO, predict
from agents.kyc_identity.schema import AgentHealth, KycIdentityInput, KycIdentityOutput


router = APIRouter(tags=["kyc_identity"])


@router.post("/predict", response_model=KycIdentityOutput)
def predict_route(payload: KycIdentityInput) -> dict[str, object]:
    return predict(payload.model_dump())


@router.get("/health", response_model=AgentHealth)
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "agent": "kyc",
        "model_version": MODEL_INFO.get("version", APP_VERSION),
    }


@router.get("/schema")
def schema() -> dict[str, object]:
    return {"fields": schema_fields(KycIdentityInput)}
