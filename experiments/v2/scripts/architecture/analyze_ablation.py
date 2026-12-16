"""Analiza los pares congelados del cierre, sin volver a ejecutar modelos."""

import csv
from collections import Counter
from statistics import median

import numpy as np
from analyze_architecture import contrast, read, responses
from corpus import SEED
from planner_ablation import BASE, HERE, frozen, write

ROOT = HERE / "reports/cierre-v2/resultados"
METHODS = ("V1", "V2", "neutral")


def analyze(cases, rows, refs, name):
    groups = {}
    assert len(rows) == len(cases) * 3
    for case in cases:
        key = case["id"]
        triple = [rows[key, m] for m in METHODS]
        a, b, _ = triple
        for r in triple:
            assert r["recent"] == a["recent"] and not set(r["recent"]) & set(r["visible"])
            assert r["memory_tokens"] <= 2048 and len(r["citations"]) <= 5
            assert set(r["visible"]) == {i for ids in r["citations"].values() for i in ids}
            assert r["evidence"] == a["evidence"] and set(r["evidence"]) == set(case["evidence"])
            hit = set(r["evidence"]) & set(r["visible"] + r["recent"])
            assert set(r["hits"]) == hit
            if r["evidence"]:
                assert r["recall"] == len(hit) / len(r["evidence"])
            if r["method"] != "neutral":
                ref = refs[name, key, r["method"]]
                assert all(
                    r[k] == ref[k]
                    for k in ("citations", "hits", "recent", "query", "route", "visible")
                )
        if a["evidence"]:
            groups.setdefault("total", []).append(triple)
            if a["category"] in ("posición", "tiempo", "autor"):
                groups.setdefault("principal", []).append(triple)
                if b["route"] != "fallback":
                    groups.setdefault("principal_valid", []).append(triple)
            groups.setdefault(a["category"], []).append(triple)
    metrics = {}
    for label, items in groups.items():
        metrics[label] = {}
        for i, j in ((2, 1), (0, 2), (0, 1)):
            metrics[label][METHODS[j] + "-" + METHODS[i]] = contrast(
                [(t[i], t[j]) for t in items], np.random.default_rng(SEED)
            )
    return dict(
        coverage=metrics,
        unchanged=sum(
            rows[c["id"], "V2"]["citations"] == rows[c["id"], "neutral"]["citations"] for c in cases
        ),
        routes=Counter(r["route"] for r in rows.values() if r["method"] == "V2"),
        undue={
            m: sum(bool(r["undue"]) for r in rows.values() if r["method"] == m) for m in METHODS
        },
        median_ms={m: median(r["ms"] for r in rows.values() if r["method"] == m) for m in METHODS},
    )


def main():
    suites, refs = frozen()
    scores = read(ROOT / "scores.jsonl")
    assert len(scores) == 3 * sum(map(len, suites.values())) + len(suites["competition"])
    summary = {}
    for name, cases in suites.items():
        rows = {
            (r["id"], r["method"]): r
            for r in scores
            if r["suite"] == name and r["method"] in METHODS
        }
        summary[name] = analyze(cases, rows, refs, name)
    inputs = []
    old = {r["id"]: r for r in read(BASE / "answers.jsonl") if r["method"] == "V2"}
    answers = read(ROOT / "answers.jsonl")
    for r in scores:
        if r["suite"] != "competition" or r["method"] == "V1":
            continue
        ref = refs["competition", r["id"], "V2"]
        if r["method"] == "ideal":
            assert [k for ids in r["citations"].values() for k in ids] == ref["evidence"]
        assert r["prompt"][0] == ref["prompt"][0]
        assert (
            r["prompt"][1]["content"].split("CONVERSACIÓN RECIENTE:")[-1]
            == ref["prompt"][1]["content"].split("CONVERSACIÓN RECIENTE:")[-1]
        )
        inputs.append({**ref, **r})
    assert len(inputs) == len(answers) == 150
    summary["same_answers_v2"] = sum(
        a["raw_answer"] == old[a["id"]]["raw_answer"] for a in answers if a["method"] == "V2"
    )
    with (ROOT / "revision.csv").open() as f:
        summary["answers"] = responses(inputs, answers, csv.DictReader(f))
    write(ROOT / "resumen.json", summary)


if __name__ == "__main__":
    main()
