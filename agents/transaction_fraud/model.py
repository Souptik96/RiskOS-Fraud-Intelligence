from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_score, recall_score

from agents.common import APP_VERSION, ARTIFACT_DIR, ROOT_DIR, load_metadata, utc_now_iso
from agents.transaction_fraud.features import baseline_statistics, build_feature_frame, build_feature_vector, detect_drift, model_columns
from agents.transaction_fraud.schema import TransactionFraudInput


MODEL_PATH = ARTIFACT_DIR / "transaction_fraud_xgb.json"
THRESHOLD_USED = 0.5
FRAUD_THRESHOLD = 0.7
REVIEW_THRESHOLD = 0.4
INFERENCE_THREADS = 2


def _load_state() -> tuple[xgb.XGBClassifier | None, dict[str, Any]]:
    metadata = load_metadata().get("models", {}).get("transaction_fraud", {})
    if not MODEL_PATH.exists():
        return None, metadata
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    model.set_params(n_jobs=INFERENCE_THREADS)
    model.get_booster().set_param({"nthread": INFERENCE_THREADS})
    return model, metadata


MODEL, MODEL_INFO = _load_state()


def train_model(train_path: Path, test_path: Path) -> dict[str, Any]:
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = build_feature_frame(train_df)
    X_test = build_feature_frame(test_df, feature_columns=X_train.columns.tolist())
    y_train = train_df["is_fraud"].astype(int)
    y_test = test_df["is_fraud"].astype(int)

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=11,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="aucpr",
        n_jobs=INFERENCE_THREADS,
        random_state=42,
    )
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= THRESHOLD_USED).astype(int)
    precision = float(precision_score(y_test, predictions, zero_division=0))
    recall = float(recall_score(y_test, predictions, zero_division=0))
    auc_pr = float(average_precision_score(y_test, probabilities))

    booster = model.get_booster()
    booster.set_param({"nthread": INFERENCE_THREADS})
    latency_samples = min(100, len(X_test))
    sample_array = X_test.iloc[:latency_samples].to_numpy(dtype=float)
    feature_names = X_train.columns.tolist()

    warmup_samples = min(5, latency_samples)
    for index in range(warmup_samples):
        sample = sample_array[index : index + 1]
        _ = booster.inplace_predict(sample)
        dmatrix = xgb.DMatrix(sample, feature_names=feature_names)
        _ = booster.predict(dmatrix, pred_contribs=True, approx_contribs=True, validate_features=False)

    started = time.perf_counter()
    for index in range(latency_samples):
        sample = sample_array[index : index + 1]
        _ = booster.inplace_predict(sample)
        dmatrix = xgb.DMatrix(sample, feature_names=feature_names)
        _ = booster.predict(dmatrix, pred_contribs=True, approx_contribs=True, validate_features=False)
    avg_latency_ms = ((time.perf_counter() - started) * 1000.0) / max(latency_samples, 1)

    if recall < 0.88:
        raise RuntimeError(f"transaction_fraud recall below threshold: {recall:.4f}")
    if precision < 0.70:
        raise RuntimeError(f"transaction_fraud precision below threshold: {precision:.4f}")
    if auc_pr < 0.82:
        raise RuntimeError(f"transaction_fraud auc_pr below threshold: {auc_pr:.4f}")
    if avg_latency_ms >= 200.0:
        raise RuntimeError(f"transaction_fraud latency above threshold: {avg_latency_ms:.2f}ms")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(MODEL_PATH)

    return {
        "version": APP_VERSION,
        "artifact": str(MODEL_PATH.relative_to(ROOT_DIR)),
        "feature_columns": X_train.columns.tolist(),
        "baseline": baseline_statistics(train_df),
        "metrics": {
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "auc_pr": round(auc_pr, 4),
            "avg_inference_ms": round(avg_latency_ms, 3),
        },
        "trained_at": utc_now_iso(),
    }


def _feature_contributions(feature_vector: Any, feature_names: list[str]) -> Any:
    if MODEL is None:
        return []
    dmatrix = xgb.DMatrix(feature_vector, feature_names=feature_names)
    raw_contributions = MODEL.get_booster().predict(
        dmatrix,
        pred_contribs=True,
        approx_contribs=True,
        validate_features=False,
    )
    return raw_contributions[0][:-1]


def _top_features(feature_vector: Any, feature_names: list[str]) -> list[dict[str, float]]:
    contributions = _feature_contributions(feature_vector, feature_names)
    ranked = []
    for feature_name, shap_value in zip(feature_names, contributions, strict=True):
        ranked.append({"feature": feature_name, "shap_value": round(float(shap_value), 6)})
    ranked.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    return ranked[:5]


def predict(input: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    transaction_id = str(input.get("transaction_id", ""))
    try:
        payload = TransactionFraudInput.model_validate(input)
        if MODEL is None:
            raise RuntimeError("transaction fraud model artifact is not loaded")

        payload_data = payload.model_dump()
        feature_names = MODEL_INFO.get("feature_columns", model_columns())
        feature_vector = build_feature_vector(payload_data, feature_columns=feature_names)
        score = float(MODEL.get_booster().inplace_predict(feature_vector)[0])
        if score >= FRAUD_THRESHOLD:
            verdict = "FRAUD"
        elif score >= REVIEW_THRESHOLD:
            verdict = "REVIEW"
        else:
            verdict = "SAFE"

        result = {
            "transaction_id": payload.transaction_id,
            "fraud_score": round(score, 6),
            "verdict": verdict,
            "threshold_used": THRESHOLD_USED,
            "top_features": _top_features(feature_vector, feature_names),
            "drift_flag": detect_drift(payload_data, MODEL_INFO.get("baseline", {})),
            "latency_ms": int(round((time.perf_counter() - started) * 1000)),
            "timestamp": utc_now_iso(),
        }
        return result
    except Exception:
        return {
            "transaction_id": transaction_id,
            "fraud_score": 0.0,
            "verdict": "REVIEW",
            "threshold_used": THRESHOLD_USED,
            "top_features": [],
            "drift_flag": False,
            "latency_ms": int(round((time.perf_counter() - started) * 1000)),
            "timestamp": utc_now_iso(),
        }
