"""Diagnóstico aislado de recuperación temática con el autor de referencia."""

import argparse
import json
import random
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import UUID

import numpy as np
from corpus import SEED, digest
from pilot import weights
from pilot2_run import provenance, write
from plans import Plan, candidates, database
from retrieval_pilot import BLOCKS, evaluate_case, instant

from ramem.conversation.models import MemoryChunk
from ramem.memory.lance import LanceMemoryIndex

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "topic_stories.json"
FORMS = ("es", "en", "indirect", "absent")
QUERIES = ("literal", "paraphrase", "typo", "mixed", "english")
THRESHOLDS = (0.55, 0.45, 0.35, 0.25)
FILLERS = (
    "Mi idea es abrir una librería con cafetería.",
    "Quiero aprender a preparar pan sin gluten.",
    "Propuse sustituir las sillas de la oficina.",
    "Mi proyecto es abrir un kiosco de periódicos.",
    "El viernes llevaré mi bicicleta al taller.",
    "El presupuesto para vacaciones es de 800 soles.",
    "Para mi proyecto de informática quiero programar una alarma.",
    "Para mi proyecto de música quiero grabar un disco.",
    "Mi idea para el domingo es limpiar la buhardilla.",
    "Pensaba renovar mi pasaporte este mes.",
    "Quiero pintar la pared de la cocina de verde.",
    "Recuerdo que la llave estaba en la mesa del comedor.",
    "Estoy pensando en regalarle una bufanda a mi hermana.",
    "I want to learn how to play the violin.",
    "I suggested moving the meeting to Friday.",
    "My project is to build a shelf for my shoes.",
    "Me interesa proponer un club de lectura.",
    "Mi plan es ordenar los recibos en carpetas.",
)
RECENT = (
    "Ya confirmé la reserva del salón.",
    "La reunión empieza a las tres.",
    "Llevaré agua y café.",
)
REPLIES = (
    "Lo tendré presente.",
    "¿Quieres añadir algo más?",
    "Gracias por el contexto.",
    "Podemos retomarlo luego.",
)


def cases(story):
    rng = random.Random(f"{SEED}/{story['id']}")
    filler = list(FILLERS)
    rng.shuffle(filler)
    target, noise, other = rng.sample(range(18), 3)
    for form in FORMS:
        history = []
        for i, text in enumerate([*filler, *RECENT]):
            if i == target and form != "absent":
                text = story[form]
            if i == noise:
                text = story["distractor"]
            reply = story["assistant"] if i == other else REPLIES[i % len(REPLIES)]
            for role, content in (("user", text), ("assistant", reply)):
                key = len(history)
                session = i // 9
                day = f"2026-11-0{session + 1}"
                history.append(
                    dict(
                        id=key,
                        session=session,
                        day=day,
                        at=f"{day}T08:{key:02}:00-05:00",
                        role=role,
                        content=content,
                    )
                )
        for style in QUERIES:
            yield dict(
                id=f"{story['id']}/{form}/{style}",
                family=story["id"],
                category=style,
                query=story["queries"][style],
                form=form,
                session=2,
                zone="America/Lima",
                at="2026-11-03T19:00:00-05:00",
                history=history,
                need="absence" if form == "absent" else "evidence",
                evidence=[] if form == "absent" else [target * 2],
                distractor=noise * 2,
                assistant=other * 2 + 1,
            )


def user_pool(case):
    with closing(database(dict(history=case["history"], today="2026-11-03"))) as db:
        ids = candidates(
            db,
            dict(history=case["history"], today="2026-11-03"),
            Plan(role="user", semantic_query=case["query"]),
        )
    return [k for k in ids if case["history"][k]["session"] != case["session"]]


def rank(case, embedder, folder):
    pool = user_pool(case)
    history = case["history"]
    index = LanceMemoryIndex(folder, embedder)
    chunks = []
    for k in pool:
        row = history[k]
        text = row["content"]
        chunks.append(
            MemoryChunk(
                chunk_id=UUID(int=k + 1),
                session_id=UUID(int=row["session"] + 1),
                message_ids=(UUID(int=k + 1),),
                text=text,
                end_offset=len(text),
                token_count=max(1, len(text) // 4),
                created_at=instant(row["at"]),
                content_hash=digest(text.encode()),
            )
        )
    index.upsert(chunks)
    vectors = {
        UUID(str(r["chunk_id"])).int - 1: np.asarray(r["vector"], dtype=np.float32)
        for r in index.rows()
    }

    def query(text):
        q = embedder.embed_query(text)
        scores = {k: float(vectors[k] @ q) for k in pool}
        if not np.isfinite(list(scores.values())).all():
            raise ValueError("Similitud no finita")
        dense = sorted(pool, key=lambda k: -scores[k])
        lexical = index.lexical_search(text, limit=len(pool))
        hybrid = index.hybrid_search(text, q.tolist(), limit=len(pool))

        def keys(rows):
            return [UUID(str(r["chunk_id"])).int - 1 for r in rows]

        return dict(scores=scores, dense=dense, lexical=keys(lexical), hybrid=keys(hybrid))

    return query


def planner(ids, query):
    def run(case, history, embedder):
        return ids, 0.0, Plan(role="user", semantic_query=query), None

    return run


def measure(case, search, embedder):
    start = perf_counter()
    ranks = search(case["query"])
    methods = {k: ranks[k][:BLOCKS] for k in ("dense", "lexical", "hybrid")}
    for threshold in THRESHOLDS:
        methods[str(threshold)] = [k for k in methods["dense"] if ranks["scores"][k] >= threshold]
    rank_ms = (perf_counter() - start) * 1000
    rows = evaluate_case(
        case, embedder, {name: planner(ids, case["query"]) for name, ids in methods.items()}
    )
    assert set(rows[0]["recent"]) == set(range(36, 42))
    for r in rows[1:]:
        assert set(r["visible"]) == set(methods[r["method"]])
    return dict(
        **{k: v for k, v in case.items() if k != "history"},
        ranks=ranks,
        rank_ms=rank_ms,
        visible={r["method"]: r["visible"] for r in rows},
        v1_ms=rows[0]["ms"],
    )


def main():
    import torch

    from ramem.memory.embeddings import EmbeddingGemmaEmbedder

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--competition", action="store_true")
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.competition:
        from competing_memories import competing_cases

        data = list(competing_cases())
        source = HERE / "competing_memories.py"
        split, size, negative = "competition", 50, 3
    else:
        stories = json.loads(SOURCE.read_text())
        data = [c for story in stories for c in cases(story)]
        source = SOURCE
        split, size, negative = "topics", 240, 15
    assert len(set(c["id"] for c in data)) == len(data) == size
    if args.smoke:
        data = [data[0], data[negative]]
    manifest = provenance(HERE / "pilot2_corpus_revised", "development")
    manifest.pop("manifest")
    manifest["models"].pop("audit")
    manifest.update(
        split=split,
        ids=[c["id"] for c in data],
        corpus=digest(json.dumps(data, sort_keys=True).encode()),
    )
    manifest["settings"].update(thresholds=list(THRESHOLDS), smoke=args.smoke)
    manifest["runtime"]["device"] = torch.cuda.get_device_name()
    for path in (source, Path(__file__)):
        manifest["source"]["experiments/v2/" + path.name] = digest(path.read_bytes())
    path = out / "run.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Cambió el protocolo")
    write(path, manifest)
    embedder = EmbeddingGemmaEmbedder(weights("embedding"), 256, device="cuda")
    rows = []
    step = 1 if args.smoke else len(QUERIES)
    for i in range(0, len(data), step):
        batch = data[i : i + step]
        path = out / f"batch-{i:03}.json"
        if not path.exists():
            with TemporaryDirectory() as folder:
                search = rank(batch[0], embedder, Path(folder))
                current = [measure(c, search, embedder) for c in batch]
                del search
            tmp = path.with_suffix(".tmp")
            write(tmp, current)
            tmp.replace(path)
        current = json.loads(path.read_text())
        assert [r["id"] for r in current] == [c["id"] for c in batch]
        rows.extend(current)
        print(len(rows), "/", len(data), flush=True)
    with (out / "scores.jsonl").open("w") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
