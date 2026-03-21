from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RiskConsultantInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)


class RiskConsultantOutput(BaseModel):
    question: str
    answer: str
    source: Literal["llm", "static_faq"]
    latency_ms: int = Field(ge=0)


class AgentHealth(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok"]
    agent: Literal["consultant"]
    model_version: str
