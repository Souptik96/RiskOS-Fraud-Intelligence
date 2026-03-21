from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from agents.common import APP_VERSION, ARTIFACT_DIR, ROOT_DIR, load_metadata
from agents.credit_risk.features import build_feature_frame, key_risk_factors, model_columns
from agents.credit_risk.schema import CreditRiskInput


MODEL_PATH = ARTIFACT_DIR / "credit_risk_lgbm.txt"


def _load_state() -> tuple[lgb.Booster | None, dict[str, Any]]:
    metadata = load_metadata().get("models", {}).get("credit_risk", {})
    if not MODEL_PATH.exists():
        return None, metadata
    return lgb.Booster(model_file=str(MODEL_PATH)), metadata


MODEL, MODEL_INFO = _load_state()


def train_model(train_path: Path, test_path: Path) -> dict[str, Any]:
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = build_feature_frame(train_df)
    X_test = build_feature_frame(test_df, feature_columns=X_train.columns.tolist())
    y_train = train_df["is_default"].astype(int)
    y_test = test_df["is_default"].astype(int)

    model = lgb.LGBMClassifier(
        n_estimators=300,
        num_leaves=31,
        learning_rate=0.05,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    auc_roc = float(roc_auc_score(y_test, probabilities))
    recall = float(recall_score(y_test, predictions, zero_division=0))
    precision = float(precision_score(y_test, predictions, zero_division=0))

    if auc_roc < 0.82:
        raise RuntimeError(f"credit_risk auc_roc below threshold: {auc_roc:.4f}")
    if recall < 0.78:
        raise RuntimeError(f"credit_risk recall below threshold: {recall:.4f}")
    if precision < 0.65:
        raise RuntimeError(f"credit_risk precision below threshold: {precision:.4f}")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(MODEL_PATH))

    return {
        "version": APP_VERSION,
        "artifact": str(MODEL_PATH.relative_to(ROOT_DIR)),
        "feature_columns": X_train.columns.tolist(),
        "metrics": {
            "auc_roc": round(auc_roc, 4),
            "recall": round(recall, 4),
            "precision": round(precision, 4),
        },
    }


def _grade(probability: float) -> str:
    if probability < 0.10:
        return "A"
    if probability < 0.20:
        return "B"
    if probability < 0.35:
        return "C"
    if probability < 0.50:
        return "D"
    return "F"


def _recommended_action(grade: str) -> str:
    if grade in {"A", "B"}:
        return "APPROVE"
    if grade in {"C", "D"}:
        return "CONDITIONAL"
    return "REJECT"


def predict(input: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    applicant_id = str(input.get("applicant_id", ""))
    try:
        payload = CreditRiskInput.model_validate(input)
        if MODEL is None:
            raise RuntimeError("credit risk model artifact is not loaded")

        frame = build_feature_frame(pd.DataFrame([payload.model_dump()]), feature_columns=MODEL_INFO.get("feature_columns", model_columns()))
        probability = float(MODEL.predict(frame)[0])
        grade = _grade(probability)
        return {
            "applicant_id": payload.applicant_id,
            "default_probability": round(probability, 6),
            "risk_grade": grade,
            "recommended_action": _recommended_action(grade),
            "key_risk_factors": key_risk_factors(payload.model_dump()),
            "latency_ms": int(round((time.perf_counter() - started) * 1000)),
        }
    except Exception:
        return {
            "applicant_id": applicant_id,
            "default_probability": 0.0,
            "risk_grade": "C",
            "recommended_action": "CONDITIONAL",
            "key_risk_factors": [],
            "latency_ms": int(round((time.perf_counter() - started) * 1000)),
        }
