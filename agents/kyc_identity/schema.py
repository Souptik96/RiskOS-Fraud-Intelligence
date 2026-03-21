from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class KycIdentityInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    application_id: str = Field(min_length=1)
    id_document_age_days: int = Field(ge=0)
    address_match_score: float = Field(ge=0.0, le=1.0)
    name_vs_id_match_score: float = Field(ge=0.0, le=1.0)
    selfie_liveness_score: float = Field(ge=0.0, le=1.0)
    num_accounts_same_address: int = Field(ge=0)
    phone_age_days: int = Field(ge=0)
    email_domain_risk: int = Field(ge=1, le=3)
    ip_country_vs_id_country_match: bool
    velocity_applications_7d: int = Field(ge=0)


class KycIdentityOutput(BaseModel):
    application_id: str
    anomaly_score: float
    verdict: Literal["PASS", "FLAG", "REJECT"]
    flagged_signals: list[str]
    latency_ms: int = Field(ge=0)


class AgentHealth(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok"]
    agent: Literal["kyc"]
    model_version: str
