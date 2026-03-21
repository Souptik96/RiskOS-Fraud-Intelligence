from __future__ import annotations

import time
from typing import Any

import pandas as pd
from rapidfuzz import fuzz, process

from agents.common import APP_VERSION, DATA_DIR, load_metadata
from agents.sanctions_pep.schema import SanctionsPepInput


LIST_PATH = DATA_DIR / "sanctions_pep_list.csv"
MODEL_INFO = load_metadata().get("models", {}).get("sanctions_pep", {})


def _load_index() -> pd.DataFrame:
    if not LIST_PATH.exists():
        return pd.DataFrame(columns=["full_name", "alias_1", "alias_2", "country", "risk_type", "risk_score", "date_added"])
    return pd.read_csv(LIST_PATH).fillna("")


INDEX = _load_index()


def _normalize(value: str) -> str:
    return " ".join(str(value).strip().lower().split())


def _score_to_band(score: float) -> tuple[float, str]:
    if score >= 1.0:
        return 1.0, "HIGH"
    if score >= 0.90:
        return 0.9, "HIGH"
    if score >= 0.75:
        return 0.7, "MEDIUM"
    if score >= 0.60:
        return 0.5, "LOW"
    return 0.0, "CLEAR"


def _empty_response(query_name: str, latency_ms: int) -> dict[str, Any]:
    clear = {
        "matched_name": "",
        "risk_type": "NONE",
        "match_score": 0.0,
        "risk_level": "CLEAR",
    }
    return {
        "query_name": query_name,
        "match_found": False,
        "best_match": clear,
        "all_matches": [],
        "latency_ms": latency_ms,
    }


def _build_search_state() -> tuple[dict[str, dict[str, Any]], list[str], list[dict[str, Any]]]:
    exact_index: dict[str, dict[str, Any]] = {}
    candidate_names: list[str] = []
    candidate_meta: list[dict[str, Any]] = []
    if INDEX.empty:
        return exact_index, candidate_names, candidate_meta

    for row in INDEX.itertuples(index=False):
        record = {
            "matched_name": str(row.full_name),
            "risk_type": str(row.risk_type),
            "risk_score": float(row.risk_score),
            "country": str(row.country),
        }
        for candidate in (str(row.full_name), str(row.alias_1), str(row.alias_2)):
            normalized = _normalize(candidate)
            if not normalized:
                continue
            candidate_names.append(normalized)
            candidate_meta.append(record)
            existing = exact_index.get(normalized)
            if existing is None or record["risk_score"] > existing["risk_score"]:
                exact_index[normalized] = record
    return exact_index, candidate_names, candidate_meta


EXACT_INDEX, CANDIDATE_NAMES, CANDIDATE_META = _build_search_state()


def _register_match(
    matches: dict[str, dict[str, Any]],
    record: dict[str, Any],
    mapped_score: float,
    risk_level: str,
) -> None:
    if mapped_score <= 0.0:
        return
    candidate = {
        "matched_name": record["matched_name"],
        "risk_type": record["risk_type"],
        "match_score": round(mapped_score, 3),
        "risk_level": risk_level,
        "_sort": record["risk_score"],
    }
    existing = matches.get(record["matched_name"])
    if existing is None or (candidate["match_score"], candidate["_sort"]) > (existing["match_score"], existing["_sort"]):
        matches[record["matched_name"]] = candidate


def screen(input: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    query_name = str(input.get("query_name", ""))
    try:
        payload = SanctionsPepInput.model_validate(input)
        query = _normalize(payload.query_name)
        if not query or not CANDIDATE_NAMES:
            return _empty_response(payload.query_name, int(round((time.perf_counter() - started) * 1000)))

        country_query = _normalize(payload.country or "")
        matches: dict[str, dict[str, Any]] = {}
        exact_match = EXACT_INDEX.get(query)
        if exact_match is not None:
            _register_match(matches, exact_match, 1.0, "HIGH")

        fuzzy_matches = process.extract(
            query,
            CANDIDATE_NAMES,
            scorer=fuzz.token_sort_ratio,
            score_cutoff=60,
            limit=50,
        )
        for _, raw_score, index in fuzzy_matches:
            record = CANDIDATE_META[index]
            raw = float(raw_score) / 100.0
            if country_query and record["country"] and country_query == _normalize(record["country"]):
                raw = min(raw + 0.03, 1.0)
            mapped_score, risk_level = _score_to_band(raw)
            _register_match(matches, record, mapped_score, risk_level)

        ranked_matches = sorted(matches.values(), key=lambda item: (item["match_score"], item["_sort"]), reverse=True)
        cleaned_matches = [{key: value for key, value in item.items() if not key.startswith("_")} for item in ranked_matches[:10]]
        if not cleaned_matches:
            return _empty_response(payload.query_name, int(round((time.perf_counter() - started) * 1000)))

        return {
            "query_name": payload.query_name,
            "match_found": True,
            "best_match": cleaned_matches[0],
            "all_matches": cleaned_matches,
            "latency_ms": int(round((time.perf_counter() - started) * 1000)),
        }
    except Exception:
        return _empty_response(query_name, int(round((time.perf_counter() - started) * 1000)))
