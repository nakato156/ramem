"""Corpus slm-v2: el corpus slm-v1 más preguntas sin respuesta de SQuAD-es v2.

Uso: python experiments/slm-finetune/corpus.py
"""

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "slm-comparison"))
import prepare as v1  # noqa: E402  (el guion que construyó slm-v1)

from ramem.training.prepare import _is_validation  # noqa: E402

SOURCE = Path("data/raw/squad-es-parquet/v2.0.0/train/0000.parquet")
EXPECTED = "c9888471e1c3e715226cbc8d8e7864aa160c0675ff38def44b9b1e97741c60e2"
OLD, OUT = Path("data/processed/slm-v1"), Path("data/processed/slm-v2")
QUOTA = dict(train=1500, development=100)
# Redacción variada y sin las palabras de las plantillas sintéticas ("ficha", "maqueta").
PHRASES = (
    "No encuentro ese dato en la memoria.",
    "Eso no aparece en lo que tengo registrado.",
    "No tengo información para responder eso.",
    "La memoria no menciona ese dato.",
    "No consta esa información en los mensajes.",
    "No dispongo de evidencia para contestar.",
    "Ese dato no figura en la conversación.",
    "No hay nada registrado sobre eso.",
    "No puedo responderlo con la información disponible.",
    "Los mensajes no dicen nada al respecto.",
    "No tengo ese dato.",
    "Esa información no está en lo que me contaste.",
)


def main():
    settings = yaml.safe_load((HERE / "params.yaml").read_text())
    old = {}
    for split in QUOTA:
        path = OLD / f"{split}.jsonl"
        v1.require(v1.sha256(path) == settings["data"]["slm-v1"][path.name], f"{path} cambió")
        old[split] = v1.read_jsonl(path)
    v1.require(v1.sha256(SOURCE) == EXPECTED, "El archivo de SQuAD-es v2 cambió")

    used = [r for r in old["train"] if r["category"] == "extractive"]
    longest = max(len(r["messages"][0]["content"]) for r in used)
    # Nada de lo nuevo puede coincidir con lo ya entrenado ni con lo que se evalúa.
    taken = {v1.normalized(r["messages"][0]["content"]) for r in used}
    taken |= {v1.normalized(r["query"]) for rows in old.values() for r in rows}
    for line in Path("data/processed/contexts.jsonl").read_text().splitlines():
        case = json.loads(line)
        taken |= {v1.normalized(case["query"])}
        taken |= {v1.normalized(m["content"]) for m in case["messages"]}
    for row in v1.load_mlqa():
        taken |= {v1.normalized(row["context"]), v1.normalized(row["question"])}

    pools = dict(train=[], development=[])
    for row in pq.read_table(SOURCE).to_pylist():
        context, question = v1.normalized(row["context"]), v1.normalized(row["question"])
        if row["answers"]["text"] or len(row["context"]) > longest:
            continue
        if context in taken or question in taken:
            continue
        split = "development" if _is_validation(v1.normalized(row["title"]), 5) else "train"
        pools[split].append(row)

    chosen = {}
    for split, pool in pools.items():
        pool.sort(key=lambda row: v1.fingerprint(f"{v1.SEED}/{row['id']}"))
        picked, questions = [], set()
        for row in pool:  # una sola vez cada pregunta
            if v1.normalized(row["question"]) not in questions and len(picked) < QUOTA[split]:
                questions.add(v1.normalized(row["question"]))
                picked.append(row)
        v1.require(len(picked) == QUOTA[split], f"Faltan preguntas sin respuesta para {split}")
        chosen[split] = [
            v1.example(
                "squad2:" + row["id"],
                "squad-" + v1.fingerprint(v1.normalized(row["title"]))[:16],
                "squad-es-v2",
                "extractive_absence",
                row["question"],
                [v1.message("user", row["context"])],
                "insufficient",
                [],
                PHRASES[int(v1.fingerprint(row["id"])[:8], 16) % len(PHRASES)],
            )
            for row in picked
        ]

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = dict(source=str(SOURCE), source_sha256=EXPECTED, revision=v1.SQUAD_REVISION)
    for split, rows in chosen.items():
        path = OUT / f"{split}.jsonl"
        path.write_text("".join(map(v1.json_line, old[split] + rows)), encoding="utf-8")
        manifest[split] = dict(
            sha256=v1.sha256(path),
            rows=len(old[split]) + len(rows),
            added_ids=[r["id"] for r in rows],
        )
        print(path, manifest[split]["rows"], manifest[split]["sha256"])
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
