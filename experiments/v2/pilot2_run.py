"""Ejecuta y resume el segundo piloto. Los resultados se guardan por pregunta."""

import argparse
import importlib.metadata
import json
import os
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np
from corpus import SEED, digest
from pilot import MODELS, weights
from pilot2_corpus import CATEGORIES, ROOT, audit, historical, load
from retrieval_pilot import METHODS, evaluate_case

HERE = Path(__file__).resolve().parent
METRICS = ("recall", "complete", "undue")
LABELS = ("Evidencia indispensable", "Evidencia completa", "Recuperación indebida")


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def provenance(root, split):
    names = (
        "pilot2_run.py",
        "pilot2_corpus.py",
        "pilot2_revision.py",
        "retrieval_pilot.py",
        "plans.py",
        "pilot.py",
        "audit.py",
        "corpus.py",
    )
    sources = [HERE / name for name in names]
    sources.extend(sorted((HERE.parents[1] / "src" / "ramem").rglob("*.py")))
    return dict(
        split=split,
        manifest=digest((root / "manifest.json").read_bytes()),
        source={
            str(path.relative_to(HERE.parents[1])): digest(path.read_bytes()) for path in sources
        },
        models={name: list(MODELS[name]) for name in ("embedding", "audit")},
        settings={
            "blocks": 5,
            "memory_tokens": 2048,
            "recent_tokens": 768,
            "chars_per_token": 4,
            "dimension": 256,
            "resamples": 10000,
            "seed": SEED,
        },
        runtime={
            "python": platform.python_version(),
            **{
                name: importlib.metadata.version(name)
                for name in ("torch", "lancedb", "transformers", "sentence-transformers", "numpy")
            },
        },
    )


def review_gate(cases, automated_review=False):
    if automated_review:
        if any(row.get("annotation_origin") != "automated-review" for row in cases):
            raise ValueError(
                "La evaluación provisional requiere el corpus revisado automáticamente"
            )
        return
    if any(row.get("annotation_origin") != "human" for row in cases):
        raise ValueError("La prueba requiere planes y evidencia anotados por una persona")
    if not any(row.get("query_origin") == "human" for row in cases):
        raise ValueError("La prueba requiere preguntas redactadas por una persona")


def execute(args):
    import torch

    from ramem.memory.embeddings import EmbeddingGemmaEmbedder

    if not torch.cuda.is_available():
        raise RuntimeError("Ejecutar la comparación con GPU en Colab")
    args.output.mkdir(parents=True, exist_ok=True)
    cases = list(historical()) if args.split == "historical" else load(args.corpus, args.split)
    if args.split == "test":
        review_gate(cases, args.automated_review)
    if args.limit:
        if args.split == "test":
            raise ValueError("La prueba reservada se ejecuta completa")
        cases = cases[: args.limit]
    record = provenance(args.corpus, args.split)
    record["automated_review"] = args.automated_review
    record["runtime"]["device"] = torch.cuda.get_device_name()
    record["ids"] = [row["id"] for row in cases]
    if args.split == "test":
        expected = json.loads(args.freeze.read_text())
        for key in ("manifest", "source", "models", "settings", "automated_review"):
            if record[key] != expected[key]:
                raise ValueError(f"La configuración congelada cambió: {key}")
        report = json.loads(args.audit.read_text())
        if report["manifest"] != record["manifest"] or not report["semantic"] or report["blocking"]:
            raise ValueError("Falta la auditoría aprobada del corpus congelado")

    record = json.loads(json.dumps(record))
    previous = args.output / "run.json"
    if previous.exists() and json.loads(previous.read_text()) != record:
        raise ValueError("El directorio corresponde a otra ejecución")
    write(previous, record)
    embedder = EmbeddingGemmaEmbedder(weights("embedding"), 256, device="cuda")
    probe = (embedder.embed_query("control"), embedder.embed_documents(["control"]))
    if not all(np.isfinite(array).all() for array in probe):
        raise ValueError("EmbeddingGemma devolvió valores no finitos")
    rows = []
    for n, case in enumerate(cases):
        path = args.output / f"case-{n:03}.json"
        if path.exists():
            result = json.loads(path.read_text())
        else:
            result = evaluate_case(case, embedder)
            temp = path.with_suffix(".tmp")
            write(temp, result)
            os.replace(temp, path)
        if [(r["id"], r["method"]) for r in result] != [(case["id"], m) for m in METHODS]:
            raise ValueError(f"Resultado parcial inválido en {path}")
        rows.extend(result)
        if n % 10 == 0:
            print(f"{n + 1}/{len(cases)}", flush=True)
    summarize(rows, args.output, args.split, args.automated_review)


def paired(one, other, metric, rng):
    families = defaultdict(list)
    for left, right in zip(one, other, strict=True):
        if left["id"] != right["id"]:
            raise ValueError("Las mediciones no corresponden a las mismas preguntas")
        if left["family"] != right["family"]:
            raise ValueError(f"Familias distintas para {left['id']}")
        if (left[metric] is None) != (right[metric] is None):
            raise ValueError(f"{metric} solo es aplicable a una medición de {left['id']}")
        if left[metric] is not None:
            families[left["family"]].append(float(left[metric]) - float(right[metric]))
    if not families:
        return None
    totals = np.array([sum(values) for values in families.values()])
    sizes = np.array([len(values) for values in families.values()])
    sample = rng.integers(len(sizes), size=(10000, len(sizes)))
    means = totals[sample].sum(axis=1) / sizes[sample].sum(axis=1)
    lo, hi = np.quantile(means, (0.025, 0.975))
    return dict(
        delta=float(totals.sum() / sizes.sum()), low=float(lo), high=float(hi), families=len(sizes)
    )


def clarification(rows):
    """Separa la acción observable de aclarar de la memoria añadida ante preguntas ambiguas.

    El conteo se basa en la ruta registrada por el evaluador.
    """
    ambiguous = [r for r in rows if r["need"] == "clarify"]
    asked = [r["need"] for r in rows if r["route"] == "clarify"]
    return dict(
        ambiguous=len(ambiguous),
        clarified=asked.count("clarify"),
        unneeded=len(asked) - asked.count("clarify"),
        noise=sum(bool(r.get("citations", r["visible"])) for r in ambiguous),
    )


def decision(category, comparisons, all_categories):
    metric = "recall" if category != "ausencia o ambigüedad" else "undue"
    effect = comparisons["reglas vs V1"][metric]
    if effect is None:
        return "Inconcluso"
    if (metric == "recall" and effect["high"] < 0) or (metric == "undue" and effect["low"] > 0):
        return "Mantener V1"
    preserved = all(
        all_categories.get(cat, {}).get("reglas vs V1", {}).get("recall", {}).get("delta", -1)
        >= -0.02
        for cat in ("paráfrasis", "autor")
    )
    if (
        category in ("posición", "tiempo")
        and effect["delta"] >= 0.05
        and effect["low"] > 0
        and preserved
    ):
        return "Proponer las reglas V2"
    return "Inconcluso"


def error_counts(rows):
    totals = dict(outside_candidates=0, outside_context=0, delegated=0)
    for row in rows:
        missed = set(row["evidence"]) - set(row["hits"])
        if row["candidates"] is None:
            totals["delegated"] += len(missed)
        else:
            candidates = set(row["candidates"])
            totals["outside_candidates"] += len(missed - candidates)
            totals["outside_context"] += len(missed & candidates)
    return totals


def summarize(rows, output, split, automated_review=False):
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"], row["method"]].append(row)
    rng = np.random.default_rng(SEED)
    categories, comparisons, examples = {}, {}, []
    labels = ("reglas vs V1", "referencia vs V1", "referencia vs reglas")
    pairs = ((METHODS[1], METHODS[0]), (METHODS[2], METHODS[0]), (METHODS[2], METHODS[1]))
    for cat in dict.fromkeys(row["category"] for row in rows):
        categories[cat], comparisons[cat] = {}, {}
        for method in METHODS:
            entries = groups[cat, method]
            metrics = {}
            for key in METRICS:
                values = [entry[key] for entry in entries if entry[key] is not None]
                metrics[key] = dict(
                    rate=float(np.mean(values)) if values else None,
                    count=len(values),
                    total=float(sum(values)),
                )
            times = [r["ms"] for r in entries]
            categories[cat][method] = dict(
                metrics,
                n=len(entries),
                median_ms=float(np.median(times)),
                p95_ms=float(np.quantile(times, 0.95)),
            )
        for label, (left_method, right_method) in zip(labels, pairs, strict=True):
            left, right = groups[cat, left_method], groups[cat, right_method]
            comparisons[cat][label] = {key: paired(left, right, key, rng) for key in METRICS}
            for sign in (-1, 1):
                for a, b in zip(left, right, strict=True):
                    key = "recall" if a["recall"] is not None else "undue"
                    if a[key] is None or (a[key] - b[key]) * sign <= 0:
                        continue
                    winner, loser = (a, b) if (sign == 1) == (key == "recall") else (b, a)
                    examples.append(
                        dict(
                            category=cat,
                            comparison=label,
                            metric=key,
                            winner=winner,
                            loser=loser,
                        )
                    )
                    break
    diagnoses = {cat: error_counts(groups[cat, METHODS[2]]) for cat in categories}
    write(
        output / "summary.json",
        dict(
            categories=categories,
            intervals=comparisons,
            examples=examples,
            diagnoses=diagnoses,
            clarification={
                m: clarification([r for r in rows if r["method"] == m]) for m in METHODS
            },
        ),
    )
    report = [
        "# RaMem V2 · Recuperación de evidencia",
        "",
        {
            "historical": "Integración con el desarrollo del primer piloto.",
            "development": "Desarrollo del segundo piloto.",
            "test": "Prueba reservada del segundo piloto.",
        }[split],
        "",
        "La latencia excluye la construcción de los índices. La cobertura cuenta evidencia visible "
        "en la ventana reciente o en los bloques de memoria. La recuperación indebida mide si se "
        "añadió algún bloque de memoria a una pregunta sin evidencia.",
        "",
        "| Categoría | Método | Evidencia indispensable | Preguntas completas | "
        "Recuperación indebida | Mediana (ms) | Percentil 95 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    if automated_review:
        report[4:4] = [
            "**Resultado provisional con preguntas generadas y anotaciones "
            "revisadas automáticamente.**",
            "",
        ]
    for cat, methods in categories.items():
        for method, item in methods.items():
            cells = [
                "—"
                if item[key]["rate"] is None
                else f"{item[key]['rate']:.1%} ({item[key]['total']:g}/{item[key]['count']})"
                for key in METRICS
            ]
            report.append(
                f"| {cat} | {method} | {' | '.join(cells)} | "
                f"{item['median_ms']:.1f} | {item['p95_ms']:.1f} |"
            )
    report.extend(
        [
            "",
            "## Diferencias emparejadas",
            "",
            "Intervalos del 95 % con 10.000 remuestreos por familia. Las diferencias se "
            "expresan en puntos porcentuales.",
            "",
            "| Categoría | Comparación | Métrica | Diferencia | Intervalo del 95 % | Familias |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for cat, pairs_by_category in comparisons.items():
        for label, measures in pairs_by_category.items():
            for key, title in zip(METRICS, LABELS, strict=True):
                effect = measures[key]
                if effect:
                    report.append(
                        f"| {cat} | {label} | {title} | {effect['delta'] * 100:+.1f} | "
                        f"[{effect['low'] * 100:+.1f}, {effect['high'] * 100:+.1f}] | "
                        f"{effect['families']} |"
                    )
    report.extend(["", "## Decisión por categoría", ""])
    if split == "test":
        label = "Decisión provisional" if automated_review else "Decisión"
        report.extend([f"| Categoría | {label} |", "|---|---|"])
        for cat in CATEGORIES:
            report.append(f"| {cat} | {decision(cat, comparisons[cat], comparisons)} |")
        for cat, effects in comparisons.items():
            gap = effects["referencia vs reglas"]["recall"]
            lookup = {row["id"]: row for row in groups[cat, METHODS[1]]}
            filter_gains = sum(
                bool((set(row["hits"]) - set(rules_row["hits"])) - set(rules_row["candidates"]))
                for row in groups[cat, METHODS[2]]
                if (rules_row := lookup[row["id"]])["candidates"] is not None
            )
            if gap and gap["delta"] >= 0.10:
                if filter_gains:
                    report.append(
                        f"\nEn {cat}, los planes de referencia ganaron al menos diez puntos y "
                        f"recuperaron evidencia excluida por filtros de reglas en {filter_gains} "
                        "preguntas. Revisar esos pares antes de considerar un ajuste de "
                        "FunctionGemma."
                    )
                else:
                    report.append(
                        f"\nEn {cat}, revisar las decisiones de ruta y ordenamiento para "
                        "explicar la ventaja de los planes de referencia."
                    )
            outside, inside, delegated = diagnoses[cat].values()
            if outside or inside or delegated:
                report.append(
                    f"\nEn {cat}, los planes de referencia dejaron {outside} mensajes "
                    f"indispensables fuera de la selección de SQLite y {inside} candidatos "
                    f"fuera del contexto final. La ruta delegada a V1 omitió {delegated}."
                )
    else:
        report.append("La recomendación por categoría queda pendiente de la prueba reservada.")
    report.extend(["", "## Ejemplos de diferencias", ""])
    for item in examples:
        a, b = item["winner"], item["loser"]
        key = item["metric"]
        report.append(
            f"- {a['id']} · {a['category']} · {a['query']} "
            f"{a['method']} ({a[key]:.0%}) frente a {b['method']} ({b[key]:.0%})."
        )
    (output / "README.md").write_text("\n".join(report) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("historical", "development", "test", "audit", "freeze"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, default=ROOT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--lexical-only", action="store_true")
    parser.add_argument("--automated-review", action="store_true")
    args = parser.parse_args()
    if args.split == "audit":
        encoder = None
        if not args.lexical_only:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(weights("audit"), device="cuda")
            model.max_seq_length = 512

            def encoder(texts):
                return model.encode(
                    texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
                )

        report = audit(args.corpus, encoder)
        write(args.output, report)
        pending = sum(alert["requires_review"] for alert in report["query"]["alerts"])
        print(f"{len(report['blocking'])} bloqueos, {pending} consultas compartidas por revisar")
    elif args.split == "freeze":
        for split in ("development", "test"):
            review_gate(load(args.corpus, split), args.automated_review)
        record = provenance(args.corpus, "test")
        record["automated_review"] = args.automated_review
        write(args.output, record)
    else:
        if args.split == "test" and (args.audit is None or args.freeze is None):
            parser.error("La prueba reservada requiere --audit y --freeze")
        execute(args)


if __name__ == "__main__":
    main()
