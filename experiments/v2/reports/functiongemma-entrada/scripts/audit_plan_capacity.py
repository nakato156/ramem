"""Mide la cobertura del contrato de FunctionGemma en desarrollo, sin inferencia."""

import json
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from zoneinfo import ZoneInfo

from pilot2_corpus import load
from plans import Plan, candidates, database
from retrieval_pilot import BLOCKS, ReferencePlan, before_query, history_db, instant, select

CORPUS = Path(__file__).resolve().parents[3] / "pilot2_corpus_revised"


def translate(reference, active_session):
    """Conserva el significado de una sesión explícita en el historial de la consulta."""
    arguments = reference.model_dump(exclude={"session"})
    if reference.action == "search" and reference.session is not None:
        scopes = {"first": 0, "previous": active_session - 1, "current": active_session}
        scope = next(
            (scope for scope, session in scopes.items() if session == reference.session), None
        )
        if scope is None:
            return None
        arguments["scope"] = scope
    return Plan.model_validate(arguments)


def compare_ids(reference, actual):
    return {
        "same_ids": set(actual) == set(reference),
        "same_order": actual == reference,
    }


def audit_case(case):
    history = before_query(case)
    reference = ReferencePlan.model_validate(case["plan"])
    plan = translate(reference, case["session"])
    with closing(history_db(history)) as db:
        reference_ids = select(db, case, reference)
        # Una consulta semántica desactiva el límite durante la selección estructural.
        unlimited = {"semantic_query": reference.semantic_query or "auditoría"}
        reference_pool = select(db, case, reference.model_copy(update=unlimited))
        row = dict(
            id=case["id"],
            category=case["category"],
            action=reference.action,
            active_session=case["session"],
            annotated_session=reference.session,
            annotated_session_in_history=any(
                item["session"] == reference.session for item in history
            )
            if reference.session is not None
            else None,
            translated_scope=plan.scope if plan is not None else None,
            representable=plan is not None,
            reference_candidates=len(reference_pool),
        )
        if plan is None:
            return row

        translated = ReferencePlan.model_validate(plan.model_dump())
        row["reference_selector"] = compare_ids(reference_ids, select(db, case, translated))
        row["reference_selector_pool"] = compare_ids(
            reference_pool, select(db, case, translated.model_copy(update=unlimited))
        )

    # El ejecutor de FunctionGemma usa identificadores densos en el orden del historial.
    today = instant(case["at"]).astimezone(ZoneInfo(case["zone"])).date().isoformat()
    execution_case = dict(today=today, history=[dict(item, id=i) for i, item in enumerate(history)])
    with closing(database(execution_case)) as db:
        actual = candidates(db, execution_case, plan)
        pool = candidates(db, execution_case, plan.model_copy(update=unlimited))
    if not plan.semantic_query:
        actual = actual[:BLOCKS]
    row["functiongemma_selector"] = compare_ids(reference_ids, [history[i]["id"] for i in actual])
    row["functiongemma_selector_pool"] = compare_ids(
        reference_pool, [history[i]["id"] for i in pool]
    )
    return row


def summarize(rows):
    comparable = [row for row in rows if row["representable"]]
    return {
        "cases": len(rows),
        "representable": len(comparable),
        "unrepresentable_without_candidates": sum(
            not row["representable"] and row["reference_candidates"] == 0 for row in rows
        ),
        **{
            selector: {
                criterion: sum(row[selector][criterion] for row in comparable)
                for criterion in ("same_ids", "same_order")
            }
            for selector in (
                "reference_selector",
                "reference_selector_pool",
                "functiongemma_selector",
                "functiongemma_selector_pool",
            )
        },
    }


def main():
    rows = [audit_case(case) for case in load(CORPUS, "development")]
    categories = defaultdict(list)
    for row in rows:
        categories[row["category"]].append(row)
    report = {
        "split": "development",
        "overall": summarize(rows),
        "by_category": {category: summarize(cases) for category, cases in categories.items()},
        "by_action": {
            action: summarize([row for row in rows if row["action"] == action])
            for action in sorted({row["action"] for row in rows})
        },
        "cases": rows,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
