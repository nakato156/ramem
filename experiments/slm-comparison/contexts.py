"""Exporta contextos congelados para comparar generadores sin ejecutar modelos."""

import argparse
import hashlib
import json
import sys
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "experiments/v2"
sys.path[:0] = [str(ROOT / "src"), str(V2)]

from evidence_contract import SOURCE, audit  # noqa: E402
from paired_architecture import datasets  # noqa: E402
from retrieval_pilot import before_query, instant  # noqa: E402

from ramem.conversation.service import ConversationService  # noqa: E402
from ramem.memory.chunking import ConversationChunker  # noqa: E402

CLOSURE = V2 / "reports/cierre-v2/resultados"
ARCHITECTURE = V2 / "reports/arquitectura-v2/resultados"
SCORES_SHA256 = "f473a0e08d55ebca54765fb14520eb822a150c55c49e4903c6e4708939321892"
CONTRACT_SHA256 = "e3c48a38b0b03c6b81c62580eda3eca0df82bab351f48c929f26c98b1cc6ae1c"
CASE_FIELDS = ("id", "family", "category", "query", "need")
MESSAGE_FIELDS = ("id", "role", "content", "at")


def read_scores(path, sha256):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha256, path
    rows = [json.loads(line) for line in data.splitlines()]
    indexed = {(r["suite"], r["id"], r["method"]): r for r in rows}
    assert len(indexed) == len(rows), path
    return indexed


def prompt(query, by_id, citations, recent):
    blocks = []
    for label, ids in citations.items():
        source = [by_id[i] for i in ids]
        items = [
            SimpleNamespace(role=m["role"], content=m["content"], created_at=instant(m["at"]))
            for m in source
        ]
        last = items[-1].created_at.isoformat()
        title = f"Sesión {source[-1]['session'] + 1}"
        blocks.append(
            f"[{label}] Sesión: {title}; fecha: {last}\n{ConversationChunker._render(items)}"
        )
    context = SimpleNamespace(
        query=query,
        rendered_context="\n\n".join(blocks),
        # El servicio omite el último turno, que corresponde a la consulta actual.
        recent_messages=[*(SimpleNamespace(**m) for m in recent), None],
    )
    return ConversationService.legacy_prompt(context), sum((len(b) + 3) // 4 for b in blocks)


def frozen_context(case, suite, score):
    key = (suite, case["id"], score["method"])
    assert all(score[k] == case[k] for k in CASE_FIELDS), key
    assert sorted(case["evidence"]) == score["evidence"], key
    history = before_query(case)
    by_id = {m["id"]: m for m in history}
    assert len(history) == len(by_id), key
    assert set(case["evidence"]) <= by_id.keys(), key
    citations = score["citations"]
    assert list(citations) == [f"D{i + 1}" for i in range(len(citations))], key
    visible = [i for ids in citations.values() for i in ids]
    assert sorted(set(visible)) == score["visible"], key
    assert all(
        ids and len({by_id[i]["session"] for i in ids}) == 1 for ids in citations.values()
    ), key
    recent = sorted(
        (m for m in history if m["session"] == case["session"]),
        key=lambda m: (instant(m["at"]), m["id"]),
    )
    recent_ids = [m["id"] for m in recent]
    assert sorted(recent_ids) == score["recent"] and not set(recent_ids).intersection(visible), key
    assert (
        sum((len(m["content"]) + 3) // 4 for m in recent) + (len(case["query"]) + 3) // 4 <= 768
    ), key
    reconstructed, memory_tokens = prompt(case["query"], by_id, citations, recent)
    assert memory_tokens == score["memory_tokens"], key
    if suite == "competition":
        assert reconstructed == score["prompt"], key
    return {
        **{k: case[k] for k in CASE_FIELDS},
        "suite": suite,
        "method": score["method"],
        "messages": [{k: by_id[i][k] for k in MESSAGE_FIELDS} for i in dict.fromkeys(visible)],
        "recent": [{k: m[k] for k in MESSAGE_FIELDS} for m in recent],
        "evidence": case["evidence"],
        "prompt": score.get("prompt", reconstructed),
        "citations": citations,
    }


def fixed_contexts():
    assert audit()["sha256"] == CONTRACT_SHA256
    for story in json.loads(SOURCE.read_text(encoding="utf-8")):
        family = story["family"]
        messages = [
            dict(id=i, role=role, content=content, at=f"2026-01-01T00:00:0{i}+00:00")
            for i, (role, content) in enumerate(story["messages"], 1)
        ]
        assert len(messages) == 4 and len(story["cases"]) == 6, family
        by_id = {m["id"]: dict(m, session=0) for m in messages}
        citations = {f"D{i}": [i] for i in by_id}
        for index, (query, action, quotes) in enumerate(story["cases"], 1):
            yield dict(
                id=f"contract/{family}/{index}",
                family=family,
                category=action,
                suite="contract",
                method="fixed",
                query=query,
                need={"answer": "evidence", "insufficient": "absence", "clarify": "clarify"}[
                    action
                ],
                messages=messages,
                recent=[],
                evidence=list(dict.fromkeys(i for i, _ in quotes)),
                prompt=prompt(query, by_id, citations, [])[0],
                citations=citations,
                quotes=quotes,
            )


def contexts():
    """Devuelve los contextos recuperados y el diagnóstico de contexto fijo."""
    suites = datasets()
    run = json.loads((CLOSURE / "run.json").read_text())
    assert run["datasets"] == {
        name: hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
        for name, cases in suites.items()
    }
    assert {name: len(cases) for name, cases in suites.items()} == {
        "competition": 50,
        "development": 120,
        "test": 180,
        "topics": 240,
    }
    keys = {(suite, case["id"]) for suite, cases in suites.items() for case in cases}
    assert len(keys) == len({case_id for _, case_id in keys}) == 590
    scores = read_scores(CLOSURE / "scores.jsonl", SCORES_SHA256)
    prior_path = ARCHITECTURE / "scores.jsonl"
    prior = read_scores(prior_path, run["source"][str(prior_path.relative_to(ROOT))])
    assert prior.keys() == {(s, i, m) for s, i in keys for m in ("V1", "V2")}
    assert scores.keys() == (
        {(s, i, m) for s, i in keys for m in ("V1", "V2", "neutral")}
        | {(s, i, "ideal") for s, i in keys if s == "competition"}
    )
    result = []
    for suite, cases in suites.items():
        for case in cases:
            methods = ("V2", "neutral") if suite == "competition" else ("V2",)
            key = (suite, case["id"], "V2")
            assert prior[key].keys() == scores[key].keys(), key
            assert all(
                prior[key][k] == scores[key][k] for k in prior[key] if k not in {"ms", "planner_ms"}
            ), key
            for method in methods:
                result.append(frozen_context(case, suite, scores[suite, case["id"], method]))
    fixed = list(fixed_contexts())
    assert len(fixed) == 48
    result.extend(fixed)
    assert len({(r["id"], r["method"]) for r in result}) == len(result) == 688
    return result


def timeline_contexts(rows):
    from ramem.conversation.timeline import Turn, chronological, render
    from ramem.conversation.timeline import prompt as make_prompt

    cases = {c["id"]: c for group in datasets().values() for c in group}
    inversions = duplicates = affected = 0
    for row in rows:
        case = cases.get(row["id"])
        history = {m["id"]: m for m in before_query(case)} if case else {}
        recent = {m["id"] for m in row["recent"]}
        source = {m["id"]: m for m in row["messages"] + row["recent"]}
        ids = [i for group in row["citations"].values() for i in group]
        ids.extend(m["id"] for m in row["recent"])
        turns = []
        for i in ids:
            m = source[i]
            session = history[i]["session"] if case else 0
            at = instant(m["at"])
            if case:
                assert at == instant(history[i]["at"]) < instant(case["at"])
            turns.append(Turn(str(i), str(session), i, m["role"], m["content"], at, i in recent))
        ordered = chronological(turns)
        inversions += any(a.at > b.at for a, b in pairwise(turns))
        duplicates += len(ids) - len(ordered)
        affected += len(ids) != len(ordered)
        assert len(ordered) == len(source) == len(set(ids))
        assert all(a.at <= b.at for a, b in pairwise(ordered))
        row.update(
            timeline=True,
            recent=[],
            messages=[
                dict(source[t.sequence], session=t.session, sequence=t.sequence, recent=t.recent)
                for t in ordered
            ],
            citations={f"D{i}": [t.sequence] for i, t in enumerate(ordered, 1)},
            prompt=make_prompt(row["query"], render(ordered), structured=False),
        )
    print(f"{len(rows)} contexts, {inversions} unordered, {duplicates} overlaps in {affected} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--timeline", action="store_true")
    args = parser.parse_args()
    rows = contexts()
    if args.timeline:
        if args.output.resolve() == ROOT / "data/processed/contexts.jsonl":
            parser.error("Use otra ruta para preservar los contextos históricos")
        timeline_contexts(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=file)
