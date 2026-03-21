from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SanctionsPepInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_name: str = Field(min_length=1)
    country: str | None = None


class SanctionsMatch(BaseModel):
    matched_name: str
    risk_type: Literal["SANCTIONS", "PEP", "WATCHLIST", "NONE"]
    match_score: float = Field(ge=0.0, le=1.0)
    risk_level: Literal["HIGH", "MEDIUM", "LOW", "CLEAR"]


class SanctionsPepOutput(BaseModel):
    query_name: str
    match_found: bool
    best_match: SanctionsMatch
    all_matches: list[SanctionsMatch]
    latency_ms: int = Field(ge=0)


class AgentHealth(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok"]
    agent: Literal["sanctions"]
    model_version: str
