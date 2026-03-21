from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, recall_score

from agents.common import APP_VERSION, ARTIFACT_DIR, ROOT_DIR, load_metadata
from agents.kyc_identity.features import FEATURE_COLUMNS, build_feature_frame, flagged_signals
from agents.kyc_identity.schema import KycIdentityInput


MODEL_PATH = ARTIFACT_DIR / "kyc_isolation_forest.pkl"


def _load_state() -> tuple[IsolationForest | None, dict[str, Any]]:
    metadata = load_metadata().get("models", {}).get("kyc_identity", {})
    if not MODEL_PATH.exists():
        return None, metadata
    return joblib.load(MODEL_PATH), metadata


MODEL, MODEL_INFO = _load_state()


def train_model(train_path: Path, test_path: Path) -> dict[str, Any]:
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = build_feature_frame(train_df)
    X_test = build_feature_frame(test_df)
    y_test = test_df["is_anomaly"].astype(int)

    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42,
    )
    model.fit(X_train)

    test_records = test_df.drop(columns=["is_anomaly"]).to_dict(orient="records")
    scores = [
        _calibrated_score(float(raw_score), flagged_signals(payload))
        for raw_score, payload in zip(model.decision_function(X_test), test_records, strict=True)
    ]
    predictions = (pd.Series(scores) < 0.0).astype(int).to_numpy()
    recall = float(recall_score(y_test, predictions, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    false_positive_rate = float(fp / (fp + tn)) if (fp + tn) else 0.0

    if recall < 0.80:
        raise RuntimeError(f"kyc_identity recall below threshold: {recall:.4f}")
    if false_positive_rate > 0.15:
        raise RuntimeError(f"kyc_identity false_positive_rate above threshold: {false_positive_rate:.4f}")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    return {
        "version": APP_VERSION,
        "artifact": str(MODEL_PATH.relative_to(ROOT_DIR)),
        "feature_columns": FEATURE_COLUMNS,
        "metrics": {
            "anomaly_recall": round(recall, 4),
            "false_positive_rate": round(false_positive_rate, 4),
        },
    }


def _verdict(score: float) -> str:
    if score < -0.1:
        return "REJECT"
    if score <= 0.0:
        return "FLAG"
    return "PASS"


def _calibrated_score(raw_score: float, signals: list[str]) -> float:
    signal_penalty = max(len(signals) - 2, 0) * 0.015
    severe_penalty = 0.02 if {"low_address_match", "low_name_match", "low_selfie_liveness"}.issubset(signals) else 0.0
    return raw_score - signal_penalty - severe_penalty


def predict(input: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    application_id = str(input.get("application_id", ""))
    try:
        payload = KycIdentityInput.model_validate(input)
        if MODEL is None:
            raise RuntimeError("kyc identity model artifact is not loaded")

        frame = build_feature_frame(pd.DataFrame([payload.model_dump()]))
        signals = flagged_signals(payload.model_dump())
        score = _calibrated_score(float(MODEL.decision_function(frame)[0]), signals)
        return {
            "application_id": payload.application_id,
            "anomaly_score": round(score, 6),
            "verdict": _verdict(score),
            "flagged_signals": signals,
            "latency_ms": int(round((time.perf_counter() - started) * 1000)),
        }
    except Exception:
        return {
            "application_id": application_id,
            "anomaly_score": 0.0,
            "verdict": "FLAG",
            "flagged_signals": [],
            "latency_ms": int(round((time.perf_counter() - started) * 1000)),
        }
