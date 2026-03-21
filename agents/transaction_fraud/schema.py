from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TopFeature(BaseModel):
    feature: str
    shap_value: float


class TransactionFraudInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(min_length=1)
    amount: float = Field(ge=0.0)
    hour_of_day: int = Field(ge=0, le=23)
    is_international: bool
    merchant_category: Literal["electronics", "grocery", "wire_transfer", "restaurant", "travel"]
    transaction_velocity_1h: int = Field(ge=0)
    amount_vs_avg_ratio: float = Field(ge=0.0)
    is_new_device: bool
    distance_from_home_km: float = Field(ge=0.0)
    failed_attempts_before: int = Field(ge=0)
    account_age_days: int = Field(ge=0)


class TransactionFraudOutput(BaseModel):
    transaction_id: str
    fraud_score: float = Field(ge=0.0, le=1.0)
    verdict: Literal["FRAUD", "SAFE", "REVIEW"]
    threshold_used: float
    top_features: list[TopFeature]
    drift_flag: bool
    latency_ms: int = Field(ge=0)
    timestamp: str


class AgentHealth(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok"]
    agent: Literal["fraud"]
    model_version: str
