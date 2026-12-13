"""Verifica las decisiones de lectura y resume las comparaciones emparejadas."""

import json
from collections import Counter
from statistics import mean, median

import numpy as np
from audit_plan_capacity import translate
from corpus import SEED, digest
from diagnose_functiongemma import diagnose, write_csv
from input_experiment import HERE, VARIANTS
from pilot import parse
from pilot2_corpus import load
from pilot2_run import paired, write
from retrieval_pilot import ReferencePlan

OUT = HERE / "reports/functiongemma-entrada/resultados"
PRIMARY = {"posición", "tiempo", "autor"}


def check(case, base, row):
    assert row["query"] == case["query"] and row["evidence"] == sorted(case["evidence"])
    assert row["recent"] == base["recent"]
    hits = set(row["evidence"]) & (set(row["visible"]) | set(row["recent"]))
    assert hits == set(row["hits"])
    if row["evidence"]:
        assert row["recall"] == len(hits) / len(row["evidence"])
    if row["method"] == "V1":
        return
    trace = row["trace"]
    assert case["query"] in trace["prompt"] and trace["ids"] and trace["batch_size"] == 8
    try:
        plan = parse("FunctionGemma", trace["parser_input"])
    except (ValueError, KeyError, TypeError) as exc:
        assert type(exc).__name__ == row["error"] and row["plan"] is None and not row["candidates"]
    else:
        assert row["error"] is None and plan.model_dump(mode="json") == row["plan"]


def diagnostic(case, base, row):
    plan = row["plan"] or {}
    ref = translate(ReferencePlan.model_validate(case["plan"]), case["session"])
    trace = row["trace"]
    evidence, _ = diagnose(case, base, row)
    details = dict(
        id=row["id"],
        method=row["method"],
        category=row["category"],
        error=row["error"],
        calls=trace["raw"].count("<start_function_call>"),
        stop=trace["stop"],
        recall=row["recall"],
        topic=bool(plan.get("semantic_query")),
        excluded=sum(t["stage"] == "excluido_por_filtros" for t in evidence),
        stages=[t["stage"] for t in evidence],
    )
    if ref and row["need"] == "evidence":
        expected = ref.model_dump(mode="json")
        for field in ("scope", "role", "order", "start_date", "end_date"):
            if field == "order" and row["category"] != "posición":
                continue
            details[field] = row["route"] == "search" and plan[field] == expected[field]
    return details


def summarize(rows, original, base, details):
    evidence = [r for r in rows if r["need"] == "evidence"]
    primary = [r for r in evidence if r["category"] in PRIMARY]
    result = dict(
        coverage=mean(r["recall"] for r in evidence),
        complete=sum(r["complete"] for r in evidence),
        principal=mean(r["recall"] for r in primary),
        categories={
            cat: mean(r["recall"] for r in evidence if r["category"] == cat)
            for cat in sorted({r["category"] for r in evidence})
        },
        median_ms=median(r["ms"] for r in rows),
        undue=sum(bool(r["undue"]) for r in rows),
        clarify=sum(r["route"] == "clarify" and r["need"] == "clarify" for r in rows),
    )
    for target, control in (("original", original), ("v1", base)):
        ref = [r for r in control if r["category"] in PRIMARY]
        result[target] = paired(primary, ref, "recall", np.random.default_rng(SEED))
        result[target]["wins"] = sum(
            r["recall"] > c["recall"] for r, c in zip(primary, ref, strict=True)
        )
        result[target]["losses"] = sum(
            r["recall"] < c["recall"] for r, c in zip(primary, ref, strict=True)
        )
    if details:
        result.update(
            valid=sum(r["plan"] is not None for r in rows),
            repeats=sum(d["calls"] > 1 for d in details),
            errors=Counter(r["error"] for r in rows if r["error"]),
            actions=Counter(r["route"] for r in rows),
            thematic=sum(
                d["topic"] and d["category"] not in ("posición", "ausencia o ambigüedad")
                for d in details
            ),
            exact={
                field: sum(bool(d.get(field)) for d in details)
                for field in ("role", "scope", "order", "start_date", "end_date")
            },
            stages=Counter(s for d in details for s in d["stages"]),
        )
    return result


def main():
    root = HERE / "pilot2_corpus_revised"
    cases = load(root, "development")
    run = json.loads((OUT / "run.json").read_text())
    assert run["split"] == "development" and run["manifest"] == digest(
        (root / "manifest.json").read_bytes()
    )
    assert run["ids"] == [c["id"] for c in cases]
    rows = list(map(json.loads, (OUT / "scores.jsonl").read_text().splitlines()))
    methods = ("V1", *VARIANTS)
    assert [(r["id"], r["method"]) for r in rows] == [(c["id"], m) for c in cases for m in methods]
    groups = {m: [r for r in rows if r["method"] == m] for m in methods}
    summary = {}
    all_details = []
    for m, group in groups.items():
        details = []
        for case, base, row in zip(cases, groups["V1"], group, strict=True):
            check(case, base, row)
            if m != "V1":
                details.append(diagnostic(case, base, row))
        summary[m] = summarize(group, groups["original"], groups["V1"], details)
        all_details.extend(details)
    write(OUT / "resumen.json", summary)
    fields = dict.fromkeys(k for d in all_details for k in d)
    write_csv(OUT / "diagnostico.csv", [fields | d for d in all_details])


if __name__ == "__main__":
    main()
