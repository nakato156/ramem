"""Analiza los pares congelados del cierre, sin volver a ejecutar modelos."""

import csv
from collections import Counter
from statistics import median

import numpy as np
from analyze_architecture import contrast, read, responses, verify_context
from corpus import SEED
from pilot2_run import clarification
from planner_ablation import BASE, HERE, frozen, write
from retrieval_pilot import ordered, require

ROOT = HERE / "reports/cierre-v2/resultados"
METHODS = ("V1", "V2", "neutral")


def analyze(cases, rows, refs, name):
    groups = {}
    expected = {(case["id"], m) for case in cases for m in METHODS}
    require(rows.keys() == expected, f"{name}: las filas no son las previstas")
    for case in cases:
        key = case["id"]
        triple = [rows[key, m] for m in METHODS]
        a, b, _ = triple
        for r in triple:
            verify_context(case, r, a["recent"])
            if r["method"] != "neutral":
                ref = refs[name, key, r["method"]]
                for k in ("citations", "hits", "recent", "query", "route", "visible"):
                    require(r[k] == ref[k], f"{key} · {r['method']}: {k} difiere de la referencia")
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
    by_method = {m: [r for r in rows.values() if r["method"] == m] for m in METHODS}
    return dict(
        coverage=metrics,
        unchanged=sum(
            rows[c["id"], "V2"]["citations"] == rows[c["id"], "neutral"]["citations"] for c in cases
        ),
        routes=Counter(r["route"] for r in by_method["V2"]),
        undue={m: sum(bool(r["undue"]) for r in group) for m, group in by_method.items()},
        clarification={m: clarification(group) for m, group in by_method.items()},
        median_ms={m: median(r["ms"] for r in group) for m, group in by_method.items()},
    )


def main():
    suites, refs = frozen()
    scores = ordered(
        read(ROOT / "scores.jsonl"),
        ("suite", "id", "method"),
        [
            (name, c["id"], m)
            for name, cases in suites.items()
            for c in cases
            for m in (*METHODS, *(("ideal",) if name == "competition" else ()))
        ],
        "scores.jsonl",
    )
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
        where = f"{r['id']} · {r['method']}"
        ref = refs["competition", r["id"], "V2"]
        if r["method"] == "ideal":
            cited = [k for ids in r["citations"].values() for k in ids]
            require(cited == ref["evidence"], f"{where}: no contiene solo la evidencia anotada")
        require(r["prompt"][0] == ref["prompt"][0], f"{where}: instrucción distinta")
        recent, previous = (
            x["prompt"][1]["content"].split("CONVERSACIÓN RECIENTE:")[-1] for x in (r, ref)
        )
        require(recent == previous, f"{where}: conversación reciente o pregunta distinta")
        inputs.append({**ref, **r})
    summary["same_answers_v2"] = sum(
        a["raw_answer"] == old[a["id"]]["raw_answer"] for a in answers if a["method"] == "V2"
    )
    with (ROOT / "revision.csv").open() as f:
        summary["answers"] = responses(inputs, answers, csv.DictReader(f))
    write(ROOT / "resumen.json", summary)


if __name__ == "__main__":
    main()
