"""Auditoría local de las mediciones guardadas. Sin inferencia."""

import json
import re
from statistics import mean

import numpy as np
from corpus import SEED, digest
from diagnose_functiongemma import write_csv
from pilot2_run import write
from retrieval_pilot import require
from topic_retrieval import BLOCKS, FORMS, HERE, QUERIES, SOURCE, THRESHOLDS, cases, user_pool

OUT = HERE / "reports/recuerdo-tematico/resultados"


def words(text):
    return set(re.findall(r"[^\W\d_]{4,}", text.casefold()))


def hit(row, method):
    return bool(set(row["evidence"]) & set(row["visible"][method]))


def evidence_score(row):
    """Mayor puntuación de la evidencia entre los bloques densos; -inf si no aparece."""
    ranks = row["ranks"]
    visible = set(row["evidence"]) & set(ranks["dense"][:BLOCKS])
    return max((ranks["scores"][str(k)] for k in visible), default=-np.inf)


def calibrate(rows, feature):
    """Selecciona un corte por familia excluida. Empates favorecen el más estricto."""
    # El corte de maximum se aplica por mensaje: cuenta la evidencia, no el primer resultado.
    positive_value = evidence_score if feature == "maximum" else lambda r: r[feature]
    cutoffs = {}
    grid = np.arange(101) / 100
    for family in sorted({r["family"] for r in rows}):
        train = [r for r in rows if r["family"] != family]
        positive = [r for r in train if r["evidence"]]
        negative = [r for r in train if not r["evidence"]]
        values = np.array([positive_value(r) for r in positive])[:, None]
        found = np.array([hit(r, "dense") for r in positive])[:, None]
        recall = ((values >= grid) & found).mean(axis=0)
        abstain = (np.array([r[feature] for r in negative])[:, None] < grid).mean(axis=0)
        score = np.round((recall + abstain) / 2, 10)
        cutoffs[family] = float(grid[np.flatnonzero(score == score.max())[-1]])
    for r in rows:
        threshold = cutoffs[r["family"]]
        if feature == "maximum":
            selected = [
                k for k in r["ranks"]["dense"][:BLOCKS] if r["ranks"]["scores"][str(k)] >= threshold
            ]
        else:
            selected = r["ranks"]["dense"][:BLOCKS] if r[feature] >= threshold else []
        r["visible"][feature] = selected
    return cutoffs


def summarize(rows, method):
    pos = [r for r in rows if r["evidence"]]
    neg = [r for r in rows if not r["evidence"]]
    return dict(
        found=sum(hit(r, method) for r in pos),
        undue=sum(bool(r["visible"][method]) for r in neg),
        messages=mean(len(r["visible"][method]) for r in pos),
        distractor=sum(r["distractor"] in r["visible"][method] for r in pos),
        by_form={f: sum(hit(r, method) for r in pos if r["form"] == f) for f in FORMS[:-1]},
        by_query={q: sum(hit(r, method) for r in pos if r["category"] == q) for q in QUERIES},
    )


def main():
    stories = json.loads(SOURCE.read_text())
    data = [c for story in stories for c in cases(story)]
    run = json.loads((OUT / "run.json").read_text())
    require(run["corpus"] == digest(json.dumps(data, sort_keys=True).encode()), "Corpus distinto")
    require(run["ids"] == [c["id"] for c in data], "Identificadores de ejecución distintos")
    rows = list(map(json.loads, (OUT / "scores.jsonl").read_text().splitlines()))
    for c, r in zip(data, rows, strict=True):
        where = c["id"]
        require(all(r[k] == v for k, v in c.items() if k != "history"), f"{where}: caso distinto")
        ranks = r["ranks"]
        scores = ranks["scores"]
        dense = ranks["dense"]
        pool = user_pool(c)
        require(set(scores) == {str(k) for k in pool}, f"{where}: puntuaciones incompletas")
        require(np.isfinite(list(scores.values())).all(), f"{where}: puntuaciones no finitas")
        require(dense == sorted(pool, key=lambda k: -scores[str(k)]), f"{where}: orden denso")
        for key in ("lexical", "dense", "hybrid"):
            require(
                len(ranks[key]) == len(set(ranks[key])) and set(ranks[key]) <= set(dense),
                f"{where}: orden inválido en {key}",
            )
            require(set(ranks[key][:BLOCKS]) == set(r["visible"][key]), f"{where}: {key} visible")
        for t in THRESHOLDS:
            require(
                set(r["visible"][str(t)]) == {k for k in dense[:BLOCKS] if scores[str(k)] >= t},
                f"{where}: resultados incompatibles con el corte {t}",
            )
        require(set(r["visible"]["V1"]) <= set(range(36)), f"{where}: memoria V1 fuera de rango")
        r["maximum"] = scores[str(dense[0])]
        r["margin"] = r["maximum"] - scores[str(dense[1])]
        r["overlap"] = None
        if c["evidence"]:
            text = c["history"][c["evidence"][0]]["content"]
            r["overlap"] = len(words(text) & words(c["query"]))
    cuts = {feature: calibrate(rows, feature) for feature in ("maximum", "margin")}
    methods = list(rows[0]["visible"])
    metrics = {m: summarize(rows, m) for m in methods}
    pos = [r for r in rows if r["evidence"]]
    families = [s["id"] for s in stories]
    sample = np.random.default_rng(SEED).integers(len(families), size=(10000, len(families)))
    for m in methods:
        delta = np.array(
            [
                mean(int(hit(r, m)) - int(hit(r, "V1")) for r in pos if r["family"] == f)
                for f in families
            ]
        )
        metrics[m]["difference_v1"] = float(delta.mean())
        metrics[m]["interval_v1"] = np.quantile(delta[sample].mean(axis=1), [0.025, 0.975]).tolist()
    controls = {(r["family"], r["category"]): r for r in rows if not r["evidence"]}
    ranking = {}
    for method in ("lexical", "dense", "hybrid"):
        ranking[method] = {}
        for form in (*FORMS[:-1], "all"):
            subset = [r for r in pos if form == "all" or r["form"] == form]
            top = [r["ranks"][method][:1] for r in subset]
            ranking[method][form] = dict(
                count=len(subset),
                first=sum(r["evidence"] == ids for r, ids in zip(subset, top, strict=True)),
                distractor_first=sum(
                    r["distractor"] in ids for r, ids in zip(subset, top, strict=True)
                ),
            )
    details = []
    for r in rows:
        key = r["evidence"][0] if r["evidence"] else None
        ranks = r["ranks"]
        row = dict(
            id=r["id"],
            overlap=r["overlap"],
            absent_maximum=controls[(r["family"], r["category"])]["maximum"],
            max_score=r["maximum"],
            score_gap=r["margin"],
            score=ranks["scores"].get(str(key)),
            distractor=ranks["scores"][str(r["distractor"])],
        )
        for m in ("dense", "lexical", "hybrid"):
            row[m + "_rank"] = ranks[m].index(key) + 1 if key in ranks[m] else None
        for m in methods:
            row[m] = int(hit(r, m) if key is not None else bool(r["visible"][m]))
        details.append(row)
    write_csv(OUT / "detalle.csv", details)
    write(OUT / "resumen.json", dict(metrics=metrics, cutoffs=cuts, ranking=ranking))


if __name__ == "__main__":
    main()
