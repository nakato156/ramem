"""Verifica los pares descargados y resume la evidencia y las respuestas por familia."""

import csv
import json
import re
from collections import Counter
from itertools import combinations
from statistics import mean, median

import numpy as np
from answer_pairs import CITATION_PATTERN
from corpus import SEED, digest
from paired_architecture import HERE, datasets
from pilot2_run import clarification, paired, write
from retrieval_pilot import before_query, instant, ordered, require, verify_result

REPORT = HERE / "reports/arquitectura-v2/resultados"
METHODS = ("V1", "V2")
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


def verify_context(case, row, recent):
    """Comprueba una fila con bloques citables y los límites comunes a los constructores."""
    verify_result(case, row)
    where = f"{row['id']} · {row['method']}"
    require(row["recent"] == recent, f"{where}: ventana reciente distinta")
    prior = before_query(case)
    active = sorted(
        (m for m in prior if m["session"] == case["session"]),
        key=lambda m: (instant(m["at"]), m["id"]),
    )
    remaining = 768 - max(1, (len(case["query"].strip()) + 3) // 4)
    complete = []
    for message in reversed(active):
        remaining -= max(1, (len(message["content"].strip()) + 3) // 4)
        if remaining < 0:
            break
        complete.append(message["id"])
    require(sorted(complete) == recent, f"{where}: la ventana difiere del historial")
    require(not set(row["visible"]) & set(row["recent"]), f"{where}: memoria ya reciente")
    require(
        0 <= row["memory_tokens"] <= 2048 and len(row["citations"]) <= 5,
        f"{where}: límite excedido",
    )
    require(
        all(re.fullmatch(r"D\d+", label) and ids for label, ids in row["citations"].items()),
        f"{where}: etiquetas o bloques citables inválidos",
    )
    require(
        row["route"] not in {"skip", "clarify"} or not row["citations"],
        f"{where}: memoria en una ruta sin búsqueda",
    )
    if "plan" in row:
        route = row["plan"]["action"] if row["plan"] else "fallback"
        require(row["route"] == route, f"{where}: la ruta no corresponde al plan")


def compare(name, cases, rows, rng):
    rows = ordered(rows, ("id", "method"), [(c["id"], m) for c in cases for m in METHODS], name)
    one, two = rows[::2], rows[1::2]
    old = ordered(
        [
            r
            for r in read(HERE / "reports" / BASELINES[name] / "resultados/scores.jsonl")
            if r.get("method", "V1") == "V1"
        ],
        ("id",),
        [(c["id"],) for c in cases],
        f"{name}, referencia",
    )
    same = 0
    for c, a, b, ref in zip(cases, one, two, old, strict=True):
        visible = ref["visible"] if "method" in ref else ref["visible"]["V1"]
        same += set(a["visible"]) == set(visible)
        for r in (a, b):
            verify_context(c, r, a["recent"])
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
        clarification=[clarification(group) for group in (one, two)],
        median_ms=[median(r["ms"] for r in group) for group in (one, two)],
        median_messages=[median(len(r["visible"]) for r in group) for group in (one, two)],
        median_tokens=[median(r["memory_tokens"] for r in group) for group in (one, two)],
        coverage={k: contrast(p, rng) for k, p in groups.items()},
    )


def responses(rows, answers, review):
    result = {}
    require(
        bool(answers) and len({row["input_sha256"] for row in answers}) == 1,
        "Las respuestas deben pertenecer a una sola ejecución",
    )
    hashes = {row.get("model_sha256") for row in answers}
    require(len(hashes) == 1, "Las respuestas mezclan pesos o tokenizadores")
    for r, a, tag in zip(rows, answers, review, strict=True):
        where = f"{r['id']} · {r['method']}"
        require(
            all(r[k] == a[k] == tag[k] for k in ("id", "method")),
            f"{where}: la respuesta o su revisión corresponden a otra fila",
        )
        require(r["citations"] == a["citations"], f"{where}: bloques citables distintos")
        labels = list(dict.fromkeys(CITATION_PATTERN.findall(a["raw_answer"])))
        require(a["cited_labels"] == labels, f"{where}: las citas no se derivan del texto")
        require(
            a["truncated"] == (a["finish_reason"] == "length"), f"{where}: terminación incoherente"
        )
        cited = set(labels)
        invalid = bool(cited - r["citations"].keys())
        ids = {i for label in cited for i in r["citations"].get(label, [])}
        label = tag["label"]
        allowed = (
            {"correct", "rival", "abstain", "other"}
            if r["evidence"]
            else {"abstain", "unsupported"}
        )
        require(label in allowed, f"{where}: etiqueta de revisión inválida {label!r}")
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
    for (one, left), (two, right) in combinations(suites.items(), 2):
        for key in ("history", "query", "family"):
            shared = {json.dumps(c[key], sort_keys=True) for c in left} & {
                json.dumps(c[key], sort_keys=True) for c in right
            }
            require(not shared, f"{one} y {two} comparten {key}")
    run = json.loads((REPORT / "run.json").read_text())
    require(
        run["datasets"]
        == {k: digest(json.dumps(v, sort_keys=True).encode()) for k, v in suites.items()},
        "Los conjuntos no corresponden a la ejecución",
    )
    scores = ordered(
        read(REPORT / "scores.jsonl"),
        ("suite", "id", "method"),
        [(k, c["id"], m) for k, v in suites.items() for c in v for m in METHODS],
        "scores.jsonl",
    )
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
    # La generación se midió solo en el conjunto de recuerdos competidores.
    with (REPORT / "revision.csv").open() as f:
        summary["answers"] = responses(competing, read(REPORT / "answers.jsonl"), csv.DictReader(f))
    write(REPORT / "resumen.json", summary)


if __name__ == "__main__":
    main()
