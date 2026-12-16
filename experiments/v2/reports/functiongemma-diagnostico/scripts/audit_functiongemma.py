"""Reproduce la lectura y mide el efecto máximo de aceptar la primera llamada completa."""

import json
from collections import Counter
from contextlib import closing
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

import numpy as np
from corpus import SEED, digest
from diagnose_functiongemma import diagnose, write_csv
from evaluate import execute
from pilot import parse
from pilot2_corpus import load
from pilot2_run import paired, write
from plans import database
from pydantic import ValidationError
from retrieval_pilot import before_query, instant

HERE = Path(__file__).resolve().parents[3]
OUT = HERE / "reports/functiongemma-diagnostico/resultados"


def inspect_output(row):
    trace = row["trace"]
    text = trace["parser_input"]
    try:
        plan = parse("FunctionGemma", text)
    except (ValueError, KeyError, TypeError) as exc:
        assert type(exc).__name__ == row["error"] and row["plan"] is None
    else:
        assert plan.model_dump(mode="json") == row["plan"] and not row["error"]
        return "aceptada", None
    if text.count("<start_function_call>") == 2:
        first, sep, rest = text.partition("<end_function_call>")
        try:
            plan = parse("FunctionGemma", first + sep)
        except ValidationError as invalid:
            if trace["stop"] == "token_limit" and invalid.errors()[0]["loc"] == ("start_date",):
                return "segunda_truncada_y_fecha_invalida", None
            return "indeterminado", None
        if trace["stop"] == "token_limit" and sep not in rest:
            return "segunda_truncada", plan
        other = parse("FunctionGemma", rest)
        assert plan.model_copy(update={"end_date": None}) == other
        return "dos_completas", plan
    if row["error"] == "ValidationError" and "start_date" in trace["detail"]:
        return "fecha_inexistente", None
    if "<start_function_call>" not in text and text.startswith("I "):
        return "texto_libre", None
    return "indeterminado", None


def first_candidates(case, plan):
    history = before_query(case)
    data = dict(
        today=instant(case["at"]).astimezone(ZoneInfo(case["zone"])).date().isoformat(),
        history=[dict(row, id=i) for i, row in enumerate(history)],
    )
    assert plan.action == "search" and not plan.semantic_query
    with closing(database(data)) as db:
        return [history[i]["id"] for i in execute(db, data, plan, True, None, None)]


def main():
    corpus = HERE / "pilot2_corpus_revised"
    cases = load(corpus, "development")
    run = json.loads((OUT / "run.json").read_text())
    assert run["split"] == "development" and run["manifest"] == digest(
        (corpus / "manifest.json").read_bytes()
    )
    assert run["ids"] == [case["id"] for case in cases]
    rows = list(map(json.loads, (OUT / "scores.jsonl").read_text().splitlines()))
    base, model = rows[::2], rows[1::2]
    stages = Counter()
    details = []
    for case, one, two in zip(cases, base, model, strict=True):
        assert one["id"] == two["id"] == case["id"]
        assert case["query"] in two["trace"]["prompt"]
        assert one["evidence"] == two["evidence"] == sorted(case["evidence"])
        evidence, _ = diagnose(case, one, two)
        stages.update(row["stage"] for row in evidence)
        cause, plan = inspect_output(two)
        ids = first_candidates(case, plan) if plan else []
        found = set(two["hits"]) | (set(ids) & set(case["evidence"]))
        details.append(
            dict(
                id=case["id"],
                category=case["category"],
                cause=cause,
                stop=two["trace"]["stop"],
                expected=case["evidence"],
                hits=two["hits"],
                first_candidates=ids,
                extra_hits=sorted(found - set(two["hits"])),
                first_upper=len(found) / len(case["evidence"]) if case["evidence"] else None,
                fallback=(one if two["error"] else two)["recall"],
            )
        )
    write_csv(OUT / "diagnostico.csv", details)
    summary = dict(stages=stages, causes=Counter(d["cause"] for d in details))
    for label, cats in (("principal", {"posición", "tiempo", "autor"}), ("general", None)):
        indices = [
            i
            for i, r in enumerate(model)
            if r["need"] == "evidence" and (not cats or r["category"] in cats)
        ]
        x, y = ([group[i] for i in indices] for group in (base, model))
        summary[label] = dict(
            effect=paired(y, x, "recall", np.random.default_rng(SEED)),
            first_upper=mean(details[i]["first_upper"] for i in indices),
            fallback=mean(details[i]["fallback"] for i in indices),
        )
    write(OUT / "diagnostico.json", summary)


if __name__ == "__main__":
    main()
