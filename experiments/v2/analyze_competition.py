"""Comprueba la selección y distingue evidencia vigente, antigua y ausente."""

import json
from statistics import mean

from competing_memories import KINDS, competing_cases
from corpus import digest
from diagnose_functiongemma import write_csv
from pilot2_run import write
from topic_retrieval import HERE, user_pool

OUT = HERE / "reports/recuerdos-competidores/resultados"


def main():
    run = json.loads((OUT / "run.json").read_text())
    cases = list(competing_cases())
    assert run["split"] == "competition" and run["corpus"] == digest(
        json.dumps(cases, sort_keys=True).encode()
    )
    rows = list(map(json.loads, (OUT / "scores.jsonl").read_text().splitlines()))
    details = []
    for case, row in zip(cases, rows, strict=True):
        assert all(row[k] == v for k, v in case.items() if k != "history")
        scores = row["ranks"]["scores"]
        dense = sorted(user_pool(case), key=lambda k: -scores[str(k)])
        assert row["ranks"]["dense"] == dense
        visible = row["visible"]
        # Simulación del umbral anterior sobre mensajes que llegaron completos al contexto.
        visible["0.50"] = [k for k in visible["dense"] if scores[str(k)] >= 0.50]
        for name, ids in visible.items():
            if name == "V1":
                assert set(ids) <= set(range(36))
            elif name in row["ranks"]:
                assert set(ids) == set(row["ranks"][name][:5])
            else:
                assert set(ids) == {k for k in dense[:5] if scores[str(k)] >= float(name)}
            target = row["evidence"]
            conflict = row["category"] in KINDS[:2] and row["distractor"] in ids
            details.append(
                dict(
                    id=row["id"],
                    query=row["query"],
                    kind=row["category"],
                    method=name,
                    expected=target,
                    visible=ids,
                    hit=bool(set(target) & set(ids)),
                    conflict=conflict,
                    undue=not target and bool(ids),
                    rank=dense.index(target[0]) + 1 if target else None,
                    maximum=scores[str(dense[0])],
                )
            )
    summary = {}
    for method in rows[0]["visible"]:
        subset = [d for d in details if d["method"] == method]
        summary[method] = dict(
            hits=sum(d["hit"] for d in subset),
            clean_version=sum(
                d["kind"] in KINDS[:2] and d["hit"] and not d["conflict"] for d in subset
            ),
            wrong_only=sum(d["conflict"] and not d["hit"] for d in subset),
            both=sum(d["conflict"] and d["hit"] for d in subset),
            undue=sum(d["undue"] for d in subset),
            by_kind={
                k: sum(d["hit"] or d["undue"] for d in subset if d["kind"] == k) for k in KINDS
            },
            messages=mean(len(d["visible"]) for d in subset if d["expected"]),
        )
    write(OUT / "resumen.json", summary)
    write_csv(OUT / "detalle.csv", details)


if __name__ == "__main__":
    main()
