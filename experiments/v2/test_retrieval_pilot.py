from contextlib import closing
from datetime import date

import pytest
from pilot2_corpus import CATEGORIES, ROOT, draft, load
from pilot2_run import review_gate
from retrieval_pilot import ReferencePlan, before_query, evaluate_case, history_db, rules, select

from ramem.memory.embeddings import HashingEmbedder


def test_fecha_local_y_exclusion_del_turno_actual():
    case = dict(
        at="2026-03-30T01:00:00+02:00",
        zone="Europe/Madrid",
        session=1,
        current_message=5,
        query="¿Qué se dijo ayer?",
    )
    points = [
        "2026-03-28T22:59:59Z",
        "2026-03-28T23:00:00Z",
        "2026-03-29T21:59:59Z",
        "2026-03-29T22:00:00Z",
        "2026-03-29T23:00:00Z",
        "2026-03-29T22:01:00Z",
        "2026-03-30T04:00:00Z",
    ]
    case["history"] = [
        dict(id=i, at=stamp, session=0, role="assistant" if i == 2 else "user")
        for i, stamp in enumerate(points)
    ]
    history = before_query(case)
    assert [m["id"] for m in history] == [0, 1, 2, 3]
    plan = rules(case)
    assert plan.start_date == date(2026, 3, 29)
    with closing(history_db(history)) as db:
        assert select(db, case, plan) == [2, 1]
        plan = plan.model_copy(update={"scope": "previous", "role": "assistant"})
        assert select(db, case, plan) == [2]
        assert select(db, case, plan.model_copy(update={"session": 1})) == []
        assert db.execute("PRAGMA query_only").fetchone() == (1,)


def test_delegacion_conserva_la_evidencia_y_la_ventana_reciente():
    case = next(row for row in draft() if row["category"] == "paráfrasis")
    v1, rules_result, _ = evaluate_case(case, HashingEmbedder(256))
    assert rules_result["route"] == "v1"
    for field in ("visible", "recent", "hits", "complete"):
        assert v1[field] == rules_result[field]


def test_orden_tematico_se_limita_a_los_candidatos():
    case = next(row for row in draft() if row["category"] == "mixta")
    _, rules_result, reference = evaluate_case(case, HashingEmbedder(256))
    for result in (rules_result, reference):
        assert len(result["candidates"]) > 5
        assert len(result["visible"]) <= 5
        assert set(result["visible"]) <= set(result["candidates"])
        assert max(result["visible"]) < 12


def test_busqueda_vacia_conserva_la_ruta_y_al_inicio_usa_la_sesion_actual():
    case = next(
        row for row in draft() if row["category"] == "posición" and row["id"].endswith("-3")
    )
    assert rules(case).scope == "current"
    assert rules(dict(case, query="¿Qué pasó al inicio?")) is None
    assert rules(dict(case, query="¿Qué pasó ayer o anteayer?")) is None
    case = dict(
        case,
        query="¿Qué se dijo del horno en la sesión 9?",
        plan=dict(session=8, semantic_query="horno"),
    )
    _, rule_result, reference = evaluate_case(case, HashingEmbedder(256))
    for result in (rule_result, reference):
        assert result["route"] == "search"
        assert result["candidates"] == result["visible"] == []


def test_contexto_recortado_no_acredita_el_mensaje_completo():
    case = next(draft())
    case["history"] = [dict(case["history"][0], content="Detalle " * 2200 + "Fin del mensaje.")]
    case["plan"] = ReferencePlan(session=0, order="asc", limit=1).model_dump()
    _, rule_result, reference = evaluate_case(case, HashingEmbedder(256))
    assert reference["visible"] == rule_result["visible"] == []
    assert reference["recall"] == 0


def test_cuotas_plantillas_y_revision():
    development = load(ROOT, "development")
    test = load(ROOT, "test")
    assert len(development) == 120 and len(test) == 180
    assert {row["category"] for row in test} == set(CATEGORIES)
    for key in ("id", "family", "template"):
        assert {row[key] for row in development}.isdisjoint(row[key] for row in test)
    with pytest.raises(ValueError, match="anotados por una persona"):
        review_gate(test)


def test_revision_automatizada_conserva_la_evidencia_y_varia_el_historial():
    from pilot2_revision import revise

    cases = list(revise())
    review_gate(cases, automated_review=True)
    with pytest.raises(ValueError, match="anotados por una persona"):
        review_gate(cases)
    with pytest.raises(ValueError, match="revisado automáticamente"):
        review_gate(list(draft()), automated_review=True)
    for category in CATEGORIES:
        subset = [case for case in cases if case["category"] == category]
        assert len({len(case["history"]) for case in subset}) > 4
        for case in subset:
            plan = ReferencePlan.model_validate(case["plan"])
            with closing(history_db(before_query(case))) as db:
                assert set(case["evidence"]) <= set(select(db, case, plan))


def test_comparacion_directa_usa_solo_el_plan_del_modelo(monkeypatch):
    import retrieval_pilot
    from plans import Plan

    def unexpected(_case):
        raise AssertionError("La comparación directa no usa el enrutador de reglas")

    monkeypatch.setattr(retrieval_pilot, "rules", unexpected)
    case = next(draft())
    evidence = case["evidence"]

    def model(_case, _history, _embedder):
        return evidence, 123, Plan(order="asc", limit=1), None

    v1, v2 = evaluate_case(case, HashingEmbedder(256), model)
    assert v1["method"] == "V1"
    assert v2["method"] == "V2 FunctionGemma"
    assert v2["hits"] == evidence
    assert v2["ms"] >= 123
    assert v2["plan"]["order"] == "asc"
