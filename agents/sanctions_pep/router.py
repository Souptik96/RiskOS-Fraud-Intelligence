from __future__ import annotations

from fastapi import APIRouter

from agents.common import APP_VERSION, schema_fields
from agents.sanctions_pep.matcher import MODEL_INFO, screen
from agents.sanctions_pep.schema import AgentHealth, SanctionsPepInput, SanctionsPepOutput


router = APIRouter(tags=["sanctions_pep"])


@router.post("/screen", response_model=SanctionsPepOutput)
def screen_route(payload: SanctionsPepInput) -> dict[str, object]:
    return screen(payload.model_dump())


@router.get("/health", response_model=AgentHealth)
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "agent": "sanctions",
        "model_version": MODEL_INFO.get("version", APP_VERSION),
    }


@router.get("/schema")
def schema() -> dict[str, object]:
    return {"fields": schema_fields(SanctionsPepInput)}
