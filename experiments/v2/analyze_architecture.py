"""Verifica los pares descargados y resume la evidencia y las respuestas por familia."""

import csv
import json
from collections import Counter
from itertools import combinations
from statistics import mean, median

import numpy as np
from corpus import SEED, digest
from paired_architecture import HERE, datasets
from pilot2_run import paired, write

REPORT = HERE / "reports/arquitectura-v2/resultados"
BASELINES = {
    "competition": "recuerdos-competidores",
    "development": "functiongemma-diagnostico",
    "test": "functiongemma-vs-v1",
    "topics": "recuerdo-tematico",
}


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def contrast(pairs, rng):
    left, right = zip(*pairs, strict=True)
    return dict(
        n=len(pairs),
        recall=[mean(r["recall"] for r in group) for group in (left, right)],
        complete=[sum(r["complete"] for r in group) for group in (left, right)],
        gain=sum(a["recall"] < b["recall"] for a, b in pairs),
        loss=sum(a["recall"] > b["recall"] for a, b in pairs),
        interval=paired(right, left, "recall", rng),
    )


def compare(name, cases, rows, rng):
    one, two = rows[::2], rows[1::2]
    old = read(HERE / "reports" / BASELINES[name] / "resultados/scores.jsonl")
    ref = {
        r["id"]: r["visible"] if "method" in r else r["visible"]["V1"]
        for r in old
        if r.get("method", "V1") == "V1"
    }
    same = 0
    for c, a, b in zip(cases, one, two, strict=True):
        assert a["recent"] == b["recent"]
        assert (a["method"], b["method"]) == ("V1", "V2")
        same += set(a["visible"]) == set(ref[c["id"]])
        for r in (a, b):
            assert all(c[k] == r[k] for k in ("id", "family", "query", "category", "need"))
            assert set(r["evidence"]) == set(c["evidence"])
            assert not set(r["visible"]) & set(r["recent"])
            assert set(r["visible"]) == {i for ids in r["citations"].values() for i in ids}
            assert r["memory_tokens"] <= 2048 and len(r["citations"]) <= 5
            hits = set(c["evidence"]) & set(r["visible"] + r["recent"])
            assert set(r["hits"]) == hits
            if c["evidence"]:
                assert r["recall"] == len(hits) / len(c["evidence"])
                assert r["complete"] == (hits == set(c["evidence"]))
    positive = [(a, b) for a, b in zip(one, two, strict=True) if a["evidence"]]
    groups = {"total": positive}
    primary = [p for p in positive if p[0]["category"] in ("posición", "tiempo", "autor")]
    if primary:
        groups["principal"] = primary
    for a, b in positive:
        groups.setdefault(a["category"], []).append((a, b))
    if name == "topics":
        for c, a, b in zip(cases, one, two, strict=True):
            if c["evidence"]:
                groups.setdefault(c["form"], []).append((a, b))
    plans = [r["plan"] for r in two if r["plan"]]
    position = [(c, r) for c, r in zip(cases, two, strict=True) if c["category"] == "posición"]
    opposites = [
        (a, b)
        for (x, a), (y, b) in combinations(position, 2)
        if x["family"] == y["family"]
        and x["plan"]["order"] != y["plan"]["order"]
        and {k: v for k, v in x["plan"].items() if k != "order"}
        == {k: v for k, v in y["plan"].items() if k != "order"}
    ]
    temporal = [(c, r) for c, r in zip(cases, two, strict=True) if c["category"] == "tiempo"]
    correct_dates = [
        r
        for c, r in temporal
        if r["plan"]
        and all(c["plan"].get(key) == r["plan"][key] for key in ("start_date", "end_date"))
    ]
    return dict(
        role=Counter(p["role"] for p in plans),
        position_limits=Counter(r["plan"]["limit"] for c, r in position if r["plan"]),
        earliest_desc=sum(
            c["plan"]["order"] == "asc" and r["plan"] is not None and r["plan"]["order"] == "desc"
            for c, r in position
        ),
        earliest=sum(c["plan"]["order"] == "asc" for c, r in position),
        exact_dates=len(correct_dates),
        complete_without_exact_dates=sum(
            r["complete"] and r not in correct_dates for c, r in temporal
        ),
        same_v1=same,
        n=len(one),
        routes=Counter(r["route"] for r in two),
        topics=sum(bool(p["semantic_query"]) for p in plans),
        positional=sum(p["limit"] == 1 and not p["semantic_query"] for p in plans),
        opposite_pairs=len(opposites),
        identical_plans=sum(bool(a["plan"]) and a["plan"] == b["plan"] for a, b in opposites),
        absence=[sum(r["undue"] for r in group if r["need"] == "absence") for group in (one, two)],
        absent_n=sum(r["need"] == "absence" for r in one),
        median_ms=[median(r["ms"] for r in group) for group in (one, two)],
        median_messages=[median(len(r["visible"]) for r in group) for group in (one, two)],
        median_tokens=[median(r["memory_tokens"] for r in group) for group in (one, two)],
        coverage={k: contrast(p, rng) for k, p in groups.items()},
    )


def responses(rows, answers, review):
    result = {}
    for r, a, tag in zip(rows, answers, review, strict=True):
        assert all(r[k] == a[k] == tag[k] for k in ("id", "method"))
        assert r["citations"] == a["citations"]
        cited = set(a["cited_labels"])
        invalid = bool(cited - r["citations"].keys())
        ids = {i for label in cited for i in r["citations"].get(label, [])}
        label = tag["label"]
        assert label in (
            {"correct", "rival", "abstain", "other"}
            if r["evidence"]
            else {"abstain", "unsupported"}
        )
        clean = not a["truncated"] and "Sesión:" not in a["raw_answer"]
        for key in (r["category"], r["need"]):
            counts = result.setdefault(key, {}).setdefault(r["method"], Counter())
            counts[label] += 1
            counts["invalid_citation"] += invalid
            counts["truncated"] += a["truncated"]
            counts["clean_correct_cited"] += (
                clean and label == "correct" and not invalid and set(r["evidence"]) <= ids
            )
            counts["correct_cited"] += (
                label == "correct" and not invalid and set(r["evidence"]) <= ids
            )
    return result


def main():
    suites = datasets()
    for left, right in combinations(suites.values(), 2):
        for key in ("history", "query", "family"):
            assert not {json.dumps(c[key], sort_keys=True) for c in left} & {
                json.dumps(c[key], sort_keys=True) for c in right
            }
    run = json.loads((REPORT / "run.json").read_text())
    assert run["datasets"] == {
        k: digest(json.dumps(v, sort_keys=True).encode()) for k, v in suites.items()
    }
    scores = read(REPORT / "scores.jsonl")
    assert len(scores) == 2 * sum(map(len, suites.values()))
    rng = np.random.default_rng(SEED)
    summary = {
        k: compare(k, v, [r for r in scores if r["suite"] == k], rng) for k, v in suites.items()
    }
    competing = [r for r in scores if r["suite"] == "competition"]
    for key, kinds in (("distractor", ("inicial", "vigente")), ("assistant", ("sugerencia",))):
        summary["competition"][key] = [
            sum(
                c[key] in r["visible"]
                for c, r in zip(suites["competition"], competing[offset::2], strict=True)
                if c["category"] in kinds
            )
            for offset in (0, 1)
        ]
    with (REPORT / "revision.csv").open() as f:
        summary["answers"] = responses(
            [r for r in scores if "prompt" in r], read(REPORT / "answers.jsonl"), csv.DictReader(f)
        )
    write(REPORT / "resumen.json", summary)


if __name__ == "__main__":
    main()
