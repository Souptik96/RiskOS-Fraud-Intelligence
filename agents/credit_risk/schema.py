from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CreditRiskInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    applicant_id: str = Field(min_length=1)
    credit_score: int = Field(ge=300, le=850)
    debt_to_income_ratio: float = Field(ge=0.0, le=1.0)
    employment_months: int = Field(ge=0)
    num_open_accounts: int = Field(ge=0)
    payment_history_missed: int = Field(ge=0)
    loan_amount: float = Field(ge=0.0)
    revolving_utilization: float = Field(ge=0.0, le=1.0)
    recent_hard_inquiries: int = Field(ge=0)
    collateral_value: float = Field(ge=0.0)
    loan_purpose: Literal["mortgage", "personal", "auto", "consolidation", "business"]


class CreditRiskOutput(BaseModel):
    applicant_id: str
    default_probability: float = Field(ge=0.0, le=1.0)
    risk_grade: Literal["A", "B", "C", "D", "F"]
    recommended_action: Literal["APPROVE", "CONDITIONAL", "REJECT"]
    key_risk_factors: list[str]
    latency_ms: int = Field(ge=0)


class AgentHealth(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok"]
    agent: Literal["credit"]
    model_version: str
