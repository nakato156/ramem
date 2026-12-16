"""Traza las omisiones del piloto usando los planes y resultados registrados."""

import argparse
import csv
import json
from collections import Counter
from contextlib import closing
from pathlib import Path
from zoneinfo import ZoneInfo

from corpus import digest
from pilot2_corpus import load
from pilot2_run import clarification
from plans import Plan, candidates, database
from retrieval_pilot import before_query, instant, ordered, require, verify_result

METHODS = ("V1", "V2 FunctionGemma")

STAGES = (
    "visible_reciente",
    "visible_en_memoria",
    "plan_invalido",
    "excluido_por_filtros",
    "fuera_de_la_salida",
    "devuelto_sin_aparecer",
)
FILTERS = ("acción", "sesión", "autor", "inicio", "fin", "posterior_a_hoy")


def diagnose(case, v1, v2):
    where = f"{v2['id']} · {v2['method']}"
    for row in (v1, v2):
        verify_result(case, row)
    require(
        v2["route"] == (v2["plan"]["action"] if v2["plan"] else "invalid"),
        f"{where}: la ruta no corresponde al plan",
    )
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
                require(
                    [old_ids[key] for key in original_sql[:5]] == v2["candidates"],
                    f"{where}: los candidatos no reproducen el plan",
                )
        require(set(v2["candidates"]) <= set(eligible), f"{where}: candidatos no elegibles")
    else:
        require(not v2["candidates"], f"{where}: un plan inválido no devuelve candidatos")
    require(set(v2["visible"]) <= set(v2["candidates"]), f"{where}: visible sin ser candidato")
    require(v1["recent"] == v2["recent"], f"{where}: ventana reciente distinta")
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
                    plan.action != "search",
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
            require(
                bool(excluded) == (key not in eligible),
                f"{where}: los filtros no explican el mensaje {key}",
            )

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
    require(
        run["manifest"] == digest((args.corpus / "manifest.json").read_bytes()),
        "Los resultados corresponden a otro corpus",
    )
    cases = load(args.corpus, "test")
    require(run["ids"] == [case["id"] for case in cases], "Los resultados usan otras preguntas")
    rows = ordered(
        list(map(json.loads, (args.results / "scores.jsonl").read_text().splitlines())),
        ("id", "method"),
        [(key, method) for key in run["ids"] for method in METHODS],
        "scores.jsonl",
    )
    traces, comparisons = [], []
    for case, v1, v2 in zip(cases, rows[::2], rows[1::2], strict=True):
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
    write_csv(args.results / "traza-evidencia.csv", traces)
    write_csv(args.results / "diagnostico-por-pregunta.csv", comparisons)
    print(Counter(row["stage"] for row in traces))
    for method, group in zip(METHODS, (rows[::2], rows[1::2]), strict=True):
        print(method, clarification(group))


if __name__ == "__main__":
    main()
