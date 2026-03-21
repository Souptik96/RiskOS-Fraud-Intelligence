from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


MERCHANT_CATEGORIES = ["electronics", "grocery", "wire_transfer", "restaurant", "travel"]
NUMERIC_COLUMNS = [
    "amount",
    "hour_of_day",
    "transaction_velocity_1h",
    "amount_vs_avg_ratio",
    "distance_from_home_km",
    "failed_attempts_before",
    "account_age_days",
]
BOOLEAN_COLUMNS = [
    "is_international",
    "is_new_device",
]


def model_columns() -> list[str]:
    columns = NUMERIC_COLUMNS + BOOLEAN_COLUMNS
    for category in MERCHANT_CATEGORIES:
        columns.append(f"merchant_category__{category}")
    return columns


def build_feature_frame(frame: pd.DataFrame, feature_columns: list[str] | None = None) -> pd.DataFrame:
    encoded = pd.DataFrame(index=frame.index)
    for column in NUMERIC_COLUMNS:
        encoded[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    for column in BOOLEAN_COLUMNS:
        encoded[column] = frame[column].astype(bool).astype(float)
    merchant_values = frame["merchant_category"].astype(str)
    for category in MERCHANT_CATEGORIES:
        encoded[f"merchant_category__{category}"] = (merchant_values == category).astype(float)
    return encoded.reindex(columns=feature_columns or model_columns(), fill_value=0.0)


def build_feature_vector(payload: dict[str, Any], feature_columns: list[str] | None = None) -> np.ndarray:
    merchant_category = str(payload["merchant_category"])
    values: dict[str, float] = {}
    for column in NUMERIC_COLUMNS:
        values[column] = float(payload[column])
    for column in BOOLEAN_COLUMNS:
        values[column] = float(bool(payload[column]))
    for category in MERCHANT_CATEGORIES:
        values[f"merchant_category__{category}"] = float(merchant_category == category)
    ordered_columns = feature_columns or model_columns()
    return np.asarray([[values.get(column, 0.0) for column in ordered_columns]], dtype=float)


def baseline_statistics(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    baseline = {}
    for column in NUMERIC_COLUMNS:
        series = pd.to_numeric(frame[column], errors="coerce").astype(float)
        baseline[column] = {
            "mean": float(series.mean()),
            "std": float(max(series.std(ddof=0), 1e-6)),
            "p01": float(series.quantile(0.01)),
            "p99": float(series.quantile(0.99)),
        }
    return baseline


def detect_drift(payload: dict[str, Any], baseline: dict[str, dict[str, float]]) -> bool:
    for column in NUMERIC_COLUMNS:
        stats = baseline.get(column)
        if not stats:
            continue
        value = float(payload[column])
        lower = stats["p01"] - (3.0 * stats["std"])
        upper = stats["p99"] + (3.0 * stats["std"])
        if value < lower or value > upper:
            return True
    if str(payload["merchant_category"]) not in MERCHANT_CATEGORIES:
        return True
    return False
