"""Traza las omisiones del piloto usando los planes y resultados registrados."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from zoneinfo import ZoneInfo

from corpus import digest
from pilot2_corpus import load
from plans import Plan, candidates, database
from retrieval_pilot import before_query, instant

STAGES = (
    "visible_reciente",
    "visible_en_memoria",
    "plan_invalido",
    "excluido_por_filtros",
    "fuera_de_la_salida",
    "devuelto_sin_aparecer",
)
FILTERS = ("sesión", "autor", "inicio", "fin", "posterior_a_hoy")


def diagnose(case, v1, v2):
    history = before_query(case)
    old_ids = [message["id"] for message in history]
    messages = {message["id"]: message for message in history}
    today = instant(case["at"]).astimezone(ZoneInfo(case["zone"])).date().isoformat()
    plan = Plan.model_validate(v2["plan"]) if v2["plan"] else None
    eligible = None
    if plan:
        execution_case = dict(
            today=today, history=[dict(message, id=index) for index, message in enumerate(history)]
        )
        # En el ejecutor real una consulta temática omite LIMIT del SQL.
        unbounded = plan.model_copy(update={"semantic_query": "diagnóstico"})
        with closing(database(execution_case)) as db:
            eligible = [old_ids[key] for key in candidates(db, execution_case, unbounded)]
            if not plan.semantic_query:
                original_sql = candidates(db, execution_case, plan)
                assert [old_ids[key] for key in original_sql[:5]] == v2["candidates"]
        assert set(v2["candidates"]) <= set(eligible)
    assert set(v2["visible"]) <= set(v2["candidates"])
    assert v1["recent"] == v2["recent"]
    trace = []
    for key in case["evidence"]:
        row = messages[key]
        excluded = []
        if plan:
            day = row["day"]
            active = history[-1]["session"]
            scope = {"current": active, "previous": active - 1, "first": 0}.get(plan.scope)
            for label, rejects in zip(
                FILTERS,
                (
                    scope is not None and row["session"] != scope,
                    plan.role != "both" and row["role"] != plan.role,
                    plan.start_date is not None and day < plan.start_date.isoformat(),
                    plan.end_date is not None and day > plan.end_date.isoformat(),
                    day > today,
                ),
                strict=True,
            ):
                if rejects:
                    excluded.append(label)
            assert bool(excluded) == (key not in eligible)

        if key in v2["recent"]:
            stage = STAGES[0]
        elif key in v2["visible"]:
            stage = STAGES[1]
        elif plan is None:
            stage = STAGES[2]
        elif excluded:
            stage = STAGES[3]
        elif key not in v2["candidates"]:
            stage = STAGES[4]
        else:
            stage = STAGES[5]
        trace.append(
            dict(
                id=case["id"],
                category=case["category"],
                message=key,
                session=row["session"] + 1,
                day=row["day"],
                author=row["role"],
                excerpt=row["content"],
                stage=stage,
                excluded_by=excluded,
                in_v1=key in v1["hits"],
                in_v2=key in v2["hits"],
            )
        )
    return trace, eligible


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False) if isinstance(v, list | dict) else v
                    for k, v in row.items()
                }
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    run = json.loads((args.results / "run.json").read_text())
    assert run["manifest"] == digest((args.corpus / "manifest.json").read_bytes())
    cases = load(args.corpus, "test")
    assert run["ids"] == [case["id"] for case in cases]
    groups = defaultdict(dict)
    for line in (args.results / "scores.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert row["method"] not in groups[row["id"]]
        groups[row["id"]][row["method"]] = row
    assert set(groups) == set(run["ids"])
    traces, comparisons = [], []
    for case in cases:
        v1, v2 = (groups[case["id"]][method] for method in ("V1", "V2 FunctionGemma"))
        assert v1["evidence"] == v2["evidence"] == sorted(case["evidence"])
        trace, eligible = diagnose(case, v1, v2)
        traces.extend(trace)
        comparisons.append(
            dict(
                id=case["id"],
                category=case["category"],
                need=case["need"],
                query=case["query"],
                expected=case["evidence"],
                recent=v1["recent"],
                v1_memory=v1["visible"],
                v1_hits=v1["hits"],
                v1_recall=v1["recall"],
                v1_ms=v1["ms"],
                v2_status=v2["route"],
                v2_error=v2["error"],
                v2_plan=v2["plan"],
                sql_without_limit=eligible,
                v2_returned=v2["candidates"],
                v2_memory=v2["visible"],
                v2_hits=v2["hits"],
                v2_recall=v2["recall"],
                v2_amortized_ms=v2["ms"],
            )
        )
    assert sum(row["in_v1"] for row in traces) == sum(len(r["v1_hits"]) for r in comparisons)
    assert sum(row["in_v2"] for row in traces) == sum(len(r["v2_hits"]) for r in comparisons)
    write_csv(args.results / "traza-evidencia.csv", traces)
    write_csv(args.results / "diagnostico-por-pregunta.csv", comparisons)
    print(Counter(row["stage"] for row in traces))


if __name__ == "__main__":
    main()
