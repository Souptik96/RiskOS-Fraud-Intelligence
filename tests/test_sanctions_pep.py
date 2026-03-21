from __future__ import annotations

import statistics
from pathlib import Path

import pandas as pd

from agents.sanctions_pep.matcher import screen
from agents.sanctions_pep.schema import SanctionsPepOutput


ROOT_DIR = Path(__file__).resolve().parents[1]
LIST_PATH = ROOT_DIR / "data" / "sanctions_pep_list.csv"


def _typo(name: str) -> str:
    parts = name.split()
    if not parts:
        return name
    target = max(parts, key=len)
    if len(target) < 5:
        return name
    chars = list(target)
    chars[1], chars[2] = chars[2], chars[1]
    return name.replace(target, "".join(chars), 1)


def test_sanctions_matches_and_schema() -> None:
    sanctions_df = pd.read_csv(LIST_PATH)
    exact_name = str(sanctions_df.iloc[0]["full_name"])
    fuzzy_name = _typo(str(sanctions_df.iloc[1]["full_name"]))
    legitimate_name = "Alice Walker"

    exact = SanctionsPepOutput.model_validate(screen({"query_name": exact_name}))
    fuzzy = SanctionsPepOutput.model_validate(screen({"query_name": fuzzy_name}))
    clear = SanctionsPepOutput.model_validate(screen({"query_name": legitimate_name}))
    empty = SanctionsPepOutput.model_validate(screen({"query_name": ""}))

    assert exact.match_found is True
    assert exact.best_match.match_score == 1.0
    assert fuzzy.match_found is True
    assert fuzzy.best_match.match_score >= 0.85
    assert clear.match_found is False or clear.best_match.match_score < 0.6
    assert empty.match_found is False


def test_sanctions_latency() -> None:
    sanctions_df = pd.read_csv(LIST_PATH)
    latencies = []
    for name in sanctions_df["full_name"].head(20).tolist():
        payload = SanctionsPepOutput.model_validate(screen({"query_name": str(name)}))
        latencies.append(payload.latency_ms)
    assert statistics.mean(latencies) < 100
