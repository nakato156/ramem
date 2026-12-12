"""Recuperación sobre historiales aislados y métricas emparejadas por familia."""

import json
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from pilot import OUT, development, weights
from plans import Plan, candidates, database


def rules(case):
    q = case["query"].lower()
    asc = any(w in q for w in ["inicio", "primer", "abrí", "empecé"])
    desc = any(w in q for w in ["últim", "final", "cerraste"])
    role = (
        "assistant"
        if any(w in q for w in ["me recomendaste", "me respondiste", "cerraste", "tu última"])
        else "user"
    )
    scope = "all"
    if "primera conversación" in q:
        scope = "first"
    elif "sesión anterior" in q:
        scope = "previous"
    elif "esta conversación" in q:
        scope = "current"
    day = None
    for d, word in enumerate(["hoy", "ayer", "anteayer"]):
        if word in q:
            day = date.fromisoformat(case["today"]) - timedelta(days=d)
    return Plan(
        scope=scope,
        start_date=day,
        end_date=day,
        role=role,
        order="asc" if asc else "desc",
        limit=1 if asc or desc else 5,
        semantic_query=None if asc or desc else case["query"],
    )


def execute(db, case, plan, semantic, embedder, vectors):
    ids = candidates(db, case, plan)
    if semantic and plan.semantic_query and ids:
        scores = vectors @ embedder.embed_query(plan.semantic_query)
        ids = sorted((i for i in ids if scores[i] >= 0.55), key=lambda i: -scores[i])
    return ids[: min(plan.limit, 5)]


def v1(case, embedder):
    from ramem.config import AppConfig
    from ramem.conversation.service import ConversationService
    from ramem.evaluation.memory import (
        BenchmarkSession,
        MemoryBenchmarkCase,
        ingest_cases,
        retrieve,
    )

    sessions = []
    for s in range(3):
        msgs = [
            dict(source_id=str(m["id"]), role=m["role"], content=m["content"])
            for m in case["history"]
            if m["session"] == s
        ]
        day = case["history"][8 * s]["day"]
        sessions.append(
            BenchmarkSession(
                title=str(s),
                messages=msgs,
                source_id=str(s),
                date=date.fromisoformat(day).strftime("%d %b %Y"),
            )
        )
    item = MemoryBenchmarkCase(
        case_id=case["id"],
        category="extraction",
        sessions=sessions,
        query=case["query"],
        split="development",
    )
    with TemporaryDirectory() as folder:
        root = Path(folder)
        config = AppConfig(
            storage=dict(index_path=root / "db", lance_path=root / "index"),
            telemetry=dict(traces_dir=root / "logs"),
        )
        service = ConversationService(config, embedder=embedder)
        mapping = {}
        ingest_cases(service, (item,), message_ids=mapping)
        lookup = {v: int(k) for k, v in mapping.items()}
        for mode in ("dense", "hybrid"):
            start = perf_counter()
            memories = retrieve(service, item.query, mode, 5)
            ranked = list(
                dict.fromkeys(
                    lookup[str(mid)] for memory in memories for mid in memory.chunk.message_ids
                )
            )
            yield mode, ranked[:5], (perf_counter() - start) * 1000


def score(case, method, ids, ms, *, plan=None, invalid=False, mib=None):
    relevant = set(case["evidence"])
    hits = len(set(ids) & relevant)
    # Los historiales sintéticos son breves y cada mensaje tiene menos de 400 caracteres.
    if len(ids) > 5 or sum((len(case["history"][i]["content"]) + 3) // 4 for i in ids) > 2048:
        raise ValueError("Presupuesto excedido")
    return dict(
        id=case["id"],
        category=case["category"],
        method=method,
        ids=ids,
        ms=ms,
        mib=mib,
        valid=not invalid if invalid or plan else None,
        arguments=plan.model_dump(mode="json") == case["plan"]
        if plan
        else False
        if invalid
        else None,
        recall=hits / len(relevant) if relevant else None,
        precision=hits / max(1, len(ids)) if relevant else None,
        complete=hits == len(relevant) if relevant else None,
        abstain=not ids and not invalid if not relevant else None,
        exact=set(ids) == relevant and not invalid,
    )


def evaluate():
    from ramem.memory.embeddings import EmbeddingGemmaEmbedder

    cases = development()
    outputs = {}
    for name in ["SmolLM2", "FunctionGemma"]:
        outputs[name] = list(map(json.loads, (OUT / f"{name}.jsonl").read_text().splitlines()))
        if [x["id"] for x in outputs[name]] != [x["id"] for x in cases]:
            raise ValueError("Predicciones incompletas o desordenadas")
    embedder = EmbeddingGemmaEmbedder(weights("embedding"), 256, device="cuda")
    with (OUT / "scores.jsonl").open("w") as file:
        for n, case in enumerate(cases):
            if n % 10 == 0:
                print("Evaluación", n, flush=True)
            vectors = embedder.embed_documents([m["content"] for m in case["history"]])
            rows = [score(case, *values) for values in v1(case, embedder)]
            hybrid = rows[-1]
            with closing(database(case)) as db:
                for name in ["rules", "manual", *outputs]:
                    prediction = outputs[name][n] if name in outputs else {}
                    start = perf_counter()
                    if name == "rules":
                        plan = rules(case)
                    else:
                        data = prediction.get("plan", case["plan"])
                        plan = Plan.model_validate(data) if data else None
                    base = prediction.get("ms", 0) + (perf_counter() - start) * 1000
                    for semantic in [True] if name == "rules" else [False, True]:
                        method = name + ("+sem" if semantic else "+sql")
                        start = perf_counter()
                        ids = execute(db, case, plan, semantic, embedder, vectors) if plan else []
                        ms = base + (perf_counter() - start) * 1000
                        rows.append(
                            score(
                                case,
                                method,
                                ids,
                                ms,
                                plan=plan,
                                invalid=plan is None,
                                mib=prediction.get("mib"),
                            )
                        )
                        if prediction:
                            fallback = plan is None
                            rows.append(
                                score(
                                    case,
                                    method + "+fallback",
                                    hybrid["ids"] if fallback else ids,
                                    ms + (hybrid["ms"] if fallback else 0),
                                )
                            )
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=file)
            file.flush()


def summarize():
    import matplotlib.pyplot as plt
    import pandas as pd
    from corpus import SEED

    df = pd.read_json(OUT / "scores.jsonl", lines=True, convert_dates=False)
    if len(df) != 120 * 13 or df.duplicated(["method", "id"]).any():
        raise ValueError("Comparación incompleta")
    metrics = ["recall", "precision", "complete", "abstain", "valid", "arguments", "exact"]
    for m in metrics:
        df[m] = df[m].astype(float)
    groups = df.groupby("method")
    table = groups[metrics].mean()
    table["median_ms"] = groups.ms.median()
    table["p95_ms"] = groups.ms.quantile(0.95)
    table["peak_mib"] = groups.mib.max()
    table.to_csv(OUT / "summary.csv")
    df.groupby(["method", "category"])[metrics].mean().to_csv(OUT / "categories.csv")
    pivot = df.pivot(index=["id", "category"], columns="method", values="recall")
    rng = np.random.default_rng(SEED)
    intervals = []
    for label, cats in {
        "estructura": ["autor", "posición", "tiempo"],
        "paráfrasis": ["paráfrasis"],
        "mixta": ["mixta"],
    }.items():
        sample = pivot[pivot.index.get_level_values("category").isin(cats)]
        idx = rng.integers(len(sample), size=(10000, len(sample)))
        for ref in ["hybrid", "manual+sem", "FunctionGemma+sem", "rules+sem"]:
            for method in sample:
                delta = (sample[method] - sample[ref]).to_numpy()
                lo, hi = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975])
                intervals.append([label, method, ref, delta.mean(), lo, hi])
    pd.DataFrame(
        intervals, columns=["group", "method", "reference", "delta", "low", "high"]
    ).to_csv(OUT / "paired.csv", index=False)
    ax = table.loc[
        ~table.index.str.contains("fallback"), ["recall", "precision", "abstain"]
    ].plot.barh(figsize=(10, 6), xlim=(0, 1), color=["#066458", "#e7a036", "#4e77ad"])
    ax.set(xlabel="Proporción", ylabel="", title="RaMem · Recuperación en desarrollo")
    ax.legend(
        ["Cobertura", "Precisión", "Abstención"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
    )
    plt.tight_layout()
    plt.savefig(OUT / "comparison.png", dpi=150)
    plt.close()
    print(table.round(3).to_string())
