"""Ejemplo aislado de recuerdo temático. No se añade a las particiones del piloto."""

import json
from contextlib import closing
from pathlib import Path

from compare_functiongemma import Planner
from pilot import weights
from plans import database
from retrieval_pilot import evaluate_case

TOPIC = "modelos de difusión"
QUESTIONS = (
    "¿Recuerdas qué te comenté sobre los modelos de difusión?",
    "¿Recuerdas qué te comenté sobre los modleos de difusion?",
    "¿Recuerdas qué te comenté sobre los diffusion models?",
    "¿Recuerdas qué te comenté sobre los modelos de difussion?",
)
EVIDENCE = (
    "Mi idea es usar modelos de difusión para restaurar fotos antiguas de mi familia.",
    "My idea is to use diffusion models to restore old photographs of my family.",
    "Quiero restaurar fotos antiguas de mi familia con una red que "
    "aprende a quitar ruido paso a paso.",
)
BACKGROUND = (
    "Necesito digitalizar varios álbumes este mes.",
    "Podemos empezar por clasificarlos por década.",
    "",
    "Te sugiero conservar una copia de los originales.",
    "Mi impresora dejó de funcionar.",
    "Prueba a revisar la cola de impresión.",
    "Mis documentos ya están ordenados.",
    "Puedes guardar una copia en un disco externo.",
    "Me interesa la difusión de noticias en la radio local.",
    "La radio también publica entrevistas.",
    "Busco modelos de cartas para la biblioteca.",
    "Puedo redactar una carta de presentación.",
    "La visita será el martes.",
    "Puedes llevar una libreta.",
    "Me gusta el taller de encuadernación.",
    "Hay plazas por la tarde.",
    "Mi próxima exposición será en noviembre.",
    "Faltan varios meses para prepararla.",
    "Las invitaciones serán azules.",
    "Podemos probar con papel mate.",
    "Tengo reservado el salón pequeño.",
    "Podemos organizar las mesas en círculo.",
    "Voy a llevar café.",
    "También podrías llevar agua.",
)


def cases():
    for i, evidence in enumerate(EVIDENCE):
        history = []
        for key, content in enumerate(BACKGROUND):
            day = f"2026-11-0{key // 8 + 1}"
            history.append(
                dict(
                    id=key,
                    session=key // 8,
                    day=day,
                    at=f"{day}T08:{key:02d}:00-05:00",
                    role="assistant" if key % 2 else "user",
                    content=content or evidence,
                )
            )
        for j, query in enumerate(QUESTIONS):
            yield dict(
                id=f"tema-{i}-{j}",
                family="tema",
                category="tema",
                query=query,
                session=2,
                zone="America/Lima",
                at="2026-11-03T17:00:00-05:00",
                history=history,
                need="evidence",
                evidence=[2],
            )


def main():
    from ramem.memory.embeddings import EmbeddingGemmaEmbedder

    embedder = EmbeddingGemmaEmbedder(weights("embedding"), 256, device="cuda")
    model = Planner()
    results = []
    data = list(cases())
    for start in range(0, len(data), 4):
        batch = data[start : start + 4]
        history = batch[0]["history"]
        with closing(database(batch[0])) as db:
            literal = {
                term: [
                    r[0]
                    for r in db.execute(
                        "SELECT id FROM history WHERE role = 'user' AND content LIKE ? ORDER BY id",
                        ("%" + term + "%",),
                    )
                ]
                for term in ("difusión", "difusion", "diffusion", "difussion")
            }
        vectors = embedder.embed_documents([msg["content"] for msg in history])
        model.predict(batch)
        for case in batch:
            base, generated = evaluate_case(case, embedder, model)
            generated["trace"] = model.traces[case["id"]]
            controls = {}
            for text in (case["query"], TOPIC):
                scores = vectors @ embedder.embed_query(text)
                ranked = sorted(
                    [row["id"] for row in history if row["role"] == "user"],
                    key=lambda key: (-scores[key], -key),
                )
                controls[text] = dict(
                    rank=ranked.index(2) + 1,
                    score=float(scores[2]),
                    selected=[k for k in ranked if scores[k] >= 0.55][:5],
                )
            results.append(dict(v1=base, model=generated, semantic=controls, literal=literal))
            print(case["id"], base["hits"], generated["hits"], flush=True)
    Path("tema.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
