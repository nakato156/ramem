"""Pruebas pequeñas, sin inferencia ni descarga."""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from copy import deepcopy

import numpy as np
import pytest
from audit import inspect, verify
from corpus import CATEGORIES, QUOTAS, freeze, generate, read_split, serialize
from evaluate import score, v1
from pilot import messages, parse
from plans import Plan, candidates, database


def test_stable_and_isolated():
    raw = generate()
    for split, quota in QUOTAS.items():
        rows = read_split(split)
        assert Counter(r["category"] for r in rows) == dict.fromkeys(CATEGORIES, quota)
        assert serialize(rows) == serialize(raw[split])
    assert not inspect(raw)["flags"]


def test_manifest_blocks_tampering(tmp_path):
    freeze(tmp_path)
    with pytest.raises(FileExistsError):
        freeze(tmp_path)
    path = tmp_path / "train.jsonl"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Huella"):
        verify(tmp_path / "report.json", root=tmp_path)


def test_containment_and_semantics():
    a, b = read_split("development")[:2]
    clone = deepcopy(a)
    clone.update(id="different", family="other", template="other")
    report = inspect({"left": [a, b], "right": [clone]})
    assert report["coverage"] == {"left": {"right": 0.5}, "right": {"left": 1}}
    assert "fragment" in report["flags"][0][-1]
    other = read_split("train")[0]
    report = inspect({"left": [a], "right": [other]}, lambda texts: np.ones((len(texts), 1)))
    assert report["flags"][0][-1] == ["semantic"]


def test_reference_candidates_and_read_only():
    for case in read_split("development"):
        with closing(database(case)) as db:
            plan = Plan.model_validate(case["plan"])
            result = candidates(db, case, plan)
            assert set(case["evidence"]) <= set(result)
            if case["sql"]:
                assert result == [i for (i,) in db.execute(case["sql"], case["args"])]
            if not plan.semantic_query:
                assert case["evidence"] == result
            with pytest.raises(sqlite3.OperationalError):
                db.execute("DELETE FROM history")


@pytest.mark.parametrize(
    "params",
    [
        {"scope": "other"},
        {"role": "*"},
        {"limit": 11},
        {"limit": True},
        {"sql": "DELETE"},
        {"start_date": "2026-02-02", "end_date": "2026-01-01"},
    ],
)
def test_reject_invalid(params):
    with pytest.raises(ValueError):
        Plan(**params)


def test_common_parser_and_blinding():
    args = dict(action="search", role="user", limit=1)
    smol = json.dumps([dict(name="memory", arguments=args)])
    gemma = (
        "<start_function_call>call:memory{action:<escape>search<escape>,"
        "role:<escape>user<escape>,limit:1}<end_function_call>"
    )
    assert parse("FunctionGemma", gemma) == parse("SmolLM2", smol) == Plan(**args)
    assert parse("FunctionGemma", gemma + "<start_function_response>") == Plan(**args)
    with pytest.raises(ValueError):
        parse("FunctionGemma", gemma + gemma)
    for text in [smol.replace("memory", "unknown"), "[]", smol * 2]:
        with pytest.raises(ValueError):
            parse("SmolLM2", text)
    case = read_split("development")[0]
    blind = {k: case[k] for k in ("today", "query", "history")}
    assert messages("SmolLM2", case) == messages("SmolLM2", blind)


def test_failures_are_not_abstentions():
    case = next(c for c in read_split("development") if not c["evidence"])
    row = score(case, "bad", [], 1, invalid=True)
    assert not row["valid"] and not row["abstain"] and not row["exact"]


def test_v1_adapter():
    from ramem.memory.embeddings import HashingEmbedder

    case = read_split("development")[0]
    rows = list(v1(case, HashingEmbedder(256)))
    assert [x[0] for x in rows] == ["dense", "hybrid"]
    assert all(0 < len(ids) <= 5 and set(ids) <= set(range(24)) for _, ids, _ in rows)
