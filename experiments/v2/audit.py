"""Comparación cruzada. El informe solo expone identificadores y conteos."""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np
from corpus import QUOTAS, ROOT, digest, generate, read_split, serialize


def norm(value):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def features(row):
    messages = [norm(m["content"]) for m in row["history"]]
    history = " ".join(messages)
    query = norm(row["query"])
    evidence = " ".join(norm(m["content"]) for m in row["history"] if m["id"] in row["evidence"])
    words = (query + " " + history).split()
    grams = set(zip(*(words[i:] for i in range(5)), strict=False))
    keys = [
        ("family", row["family"]),
        ("history", history),
        ("template", row["template"]),
        ("example", query, history),
        ("sql", norm(row["sql"]), query),
    ]
    if evidence:
        keys.append(("evidence", query, evidence))
    keys.extend(("fragment", *messages[i : i + 2]) for i in range(len(messages) - 1))
    return keys, grams, query + " " + evidence, history


def inspect(groups, encoder=None):
    # Distintas fuentes o particiones se comparan incluso si cambian los identificadores.
    matches = defaultdict(set)
    count = {k: len(v) for k, v in groups.items()}
    features_by_group = {k: [features(r) for r in rows] for k, rows in groups.items()}
    vectors = {}
    if encoder:
        for name, items in features_by_group.items():
            vectors[name] = [encoder([x[i] for x in items]) for i in [2, 3]]
    for left, right in combinations(groups, 2):
        a, b = features_by_group[left], features_by_group[right]
        lookup = defaultdict(list)
        for i, item in enumerate(a):
            for key in item[0]:
                lookup[key].append(i)
        for j, item in enumerate(b):
            for key in item[0]:
                for i in lookup[key]:
                    matches[left, i, right, j].add(key[0])
        for i, j in product(range(len(a)), range(len(b))):
            g, h = a[i][1], b[j][1]
            if g and h and len(g & h) >= 0.85 * len(g | h):
                matches[left, i, right, j].add("jaccard")
        if encoder:
            q, h = [x @ y.T for x, y in zip(vectors[left], vectors[right], strict=True)]
            for i, j in zip(*np.where((q >= 0.92) & (h >= 0.92)), strict=True):
                matches[left, int(i), right, int(j)].add("semantic")
    covered = defaultdict(set)
    flags = []
    for (left, i, right, j), reasons in matches.items():
        covered[left, right].add(i)
        covered[right, left].add(j)
        flags.append([left, groups[left][i]["id"], right, groups[right][j]["id"], sorted(reasons)])
    return dict(
        count=count,
        semantic=bool(encoder),
        flags=flags,
        coverage={a: {b: len(covered[a, b]) / count[a] for b in groups if a != b} for a in groups},
        query=shared_queries(groups, flags),
    )


def shared_queries(groups, flags):
    """Alerta de consultas normalizadas iguales, independiente de las coincidencias que bloquean.

    Una pregunta repetida sobre historias distintas no demuestra contaminación. Se marca
    `requires_review` cuando ningún otro criterio explica alguno de los pares.
    """
    ids = {name: defaultdict(list) for name in groups}
    for name, rows in groups.items():
        for row in rows:
            if query := norm(row["query"]):
                ids[name][query].append(row["id"])
    flagged = {tuple(flag[:4]) for flag in flags}
    alerts = []
    coverage = {name: {} for name in groups}
    for left, right in combinations(groups, 2):
        common = sorted(ids[left].keys() & ids[right].keys())
        for a, b in ((left, right), (right, left)):
            coverage[a][b] = sum(len(ids[a][query]) for query in common) / len(groups[a])
        for query in common:
            pairs = {(left, i, right, j) for i in ids[left][query] for j in ids[right][query]}
            alerts.append(
                dict(
                    left=left,
                    left_ids=ids[left][query],
                    right=right,
                    right_ids=ids[right][query],
                    requires_review=not pairs <= flagged,
                )
            )
    return dict(alerts=alerts, coverage=coverage)


def verify(output, encoder=None, root=ROOT):
    raw = generate()
    groups = {s: read_split(s, root) for s in QUOTAS}
    for s, rows in groups.items():
        if serialize(rows) != serialize(raw[s]) or Counter(r["category"] for r in rows) != Counter(
            r["category"] for r in raw[s]
        ):
            raise ValueError("La partición congelada difiere del origen")
    ids = [r["id"] for rows in groups.values() for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Identificadores repetidos")
    # El corpus inicial se congela sin transformación, por lo que ambas vistas son idénticas.
    report = inspect(groups, encoder)
    report["manifest"] = digest((root / "manifest.json").read_bytes())
    Path(output).write_text(json.dumps(report, indent=2))
    if report["flags"]:
        raise ValueError(
            "Solapamiento entre particiones. Revisar los identificadores en cuarentena."
        )
    return report
