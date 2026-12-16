import gzip
import hashlib
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ramem.evaluation.memory import cases_digest, load_memory_benchmark

SCRIPT = Path(__file__).parents[2] / "scripts/evaluate/memory_benchmark.py"


def run_score(monkeypatch: pytest.MonkeyPatch, *args: object) -> None:
    monkeypatch.setattr(sys, "argv", ["memory_benchmark.py", "score", *map(str, args)])
    runpy.run_path(str(SCRIPT), run_name="__main__")


def write_rows(path: Path, rows: list[dict]) -> Path:
    content = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path.write_bytes(gzip.compress(content) if path.suffix == ".gz" else content)
    return path


def test_score_rejects_altered_or_unidentified_retrieval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = write_rows(
        tmp_path / "cases.jsonl",
        [
            {
                "case_id": "a",
                "category": "extraction",
                "query": "q",
                "sessions": [
                    {
                        "title": "t",
                        "source_id": "s1",
                        "messages": [{"source_id": "m1", "role": "user", "content": "x"}],
                    }
                ],
                "relevant_session_ids": ["s1"],
                "relevant_turn_ids": ["m1"],
            }
        ],
    )
    scores = {f"{kind}_recall@{k}": 1.0 for kind in ("session", "turn") for k in (1, 5, 10)}
    row = {
        "run": {
            "schema": 1,
            "cases_sha256": cases_digest(load_memory_benchmark(cases)),
            "code_sha256": "c",
            "config": {},
            "embedding_files": {},
            "k": 10,
        },
        "case_id": "a",
        "corpus_id": "a",
        "mode": "hybrid",
        "category": "extraction",
        "source_category": None,
        "scores": {**scores, "turn_mrr@10": 1.0},
        "ranking": [{"session": "s1", "messages": ["m1"], "start": 0, "end": 1}],
    }
    output = tmp_path / "scored.json"
    good = write_rows(tmp_path / "good.jsonl.gz", [row])
    common = ("--cases", cases, "--output", output, "--modes", "hybrid")

    run_score(monkeypatch, *common, "--retrieval", good, "--repeat-retrieval", good)
    result = json.loads(output.read_text())
    assert result["hybrid_repeat_agreement"] == 1.0
    assert result["retrieval"]["hybrid"]["turn_mrr@10"] == {"mean": 1.0, "n": 1}
    good_hash = hashlib.sha256(gzip.decompress(good.read_bytes())).hexdigest()
    assert result["input_sha256"][str(good)] == good_hash

    with pytest.raises(ValueError, match="missing"):
        run_score(monkeypatch, "--cases", cases, "--output", output, "--retrieval", good)

    old = {key: value for key, value in row.items() if key != "run"}
    for rows, message in [
        ([{**row, "scores": {**row["scores"], "turn_recall@1": 0.5}}], "stored scores differ"),
        ([{**row, "run": {**row["run"], "cases_sha256": "0"}}], "do not match cases"),
        ([old], "requires --legacy"),
    ]:
        bad = write_rows(tmp_path / "bad.jsonl", rows)
        with pytest.raises(ValueError, match=message):
            run_score(monkeypatch, *common, "--retrieval", bad)

    repeated = write_rows(tmp_path / "repeated.jsonl", [row, row])
    with pytest.raises(ValueError, match="duplicate"):
        run_score(monkeypatch, *common, "--retrieval", good, "--repeat-retrieval", repeated)

    # Historical artifacts: the report keeps the hash of the uncompressed file.
    legacy = write_rows(tmp_path / "old.jsonl.gz", [old])
    hashes = {
        "data/cases.jsonl": hashlib.sha256(cases.read_bytes()).hexdigest(),
        "runs/old.jsonl": hashlib.sha256(gzip.decompress(legacy.read_bytes())).hexdigest(),
    }
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"input_sha256": hashes}))
    run_score(monkeypatch, *common, "--retrieval", legacy, "--legacy", report)
    report.write_text(json.dumps({"input_sha256": {**hashes, "runs/old.jsonl": "0"}}))
    with pytest.raises(ValueError, match="legacy report"):
        run_score(monkeypatch, *common, "--retrieval", legacy, "--legacy", report)


def test_answer_visibility_uses_the_message_rendered_by_the_timeline() -> None:
    complete_visible_messages = runpy.run_path(str(SCRIPT))["complete_visible_messages"]
    complete = SimpleNamespace(
        evidence_id="D1", chunk=SimpleNamespace(message_ids=("id1",), text="The limit is 300.")
    )
    fragment = SimpleNamespace(
        evidence_id="D2", chunk=SimpleNamespace(message_ids=("id2",), text="The delivery")
    )
    assert complete_visible_messages(
        (complete, fragment),
        {"id1": "The limit is 300.", "id2": "The delivery arrived on Friday."},
        {"id1": "source-1", "id2": "source-2"},
    ) == {"D1": ["source-1"], "D2": []}
