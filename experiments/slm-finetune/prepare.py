"""Procesa las historias generadas hasta el corpus de entrenamiento.

Uso, desde la raíz del repositorio:
    python experiments/slm-finetune/prepare.py rows <corte>            # historias -> filas
    python experiments/slm-finetune/prepare.py judge <corte> [juez]    # ante la duda, se descarta
    python experiments/slm-finetune/prepare.py build                   # filas aprobadas -> data/processed/slm-v4

`build` necesita dos conjuntos anteriores: `dvc pull data/processed/slm-v3-full.dvc data/interim/v3-sft-eval.dvc`.
"""

# ruff: noqa: E501 (las instrucciones a los jueces son texto largo)
import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from generate import ROOT, SPEC, codex, lines, say, supported, variants, write

from ramem.conversation.timeline import structured_answer, training_prompt

OUT = Path("data/processed/slm-v4")


def rows(split):
    out, unsupported = [], []
    for spec in lines(ROOT / split / "specs.jsonl"):
        path = ROOT / split / "stories" / f"{spec['id']}.json"
        if not path.exists():
            continue
        story = json.loads(path.read_text())
        try:
            found = variants(spec, story) if supported(story, spec["language"]) else None
        except ValueError:
            found = None
        if not found:
            unsupported.append(spec["id"])
            continue
        for row in found:
            training_prompt(row["question"], row["messages"])
            structured_answer(
                json.dumps(row["target"], ensure_ascii=False),
                tuple(m["content"] for m in row["messages"]),
            )
            # Historias anteriores a este campo: las pares las escribió Opus y las impares DeepSeek.
            row["writer"] = (
                story.get("writer") or ("opus", "deepseek-flash")[int(spec["id"][-4:]) % 2]
            )
            out.append(row)
    write(ROOT / split / "rows.jsonl", out)
    print(
        len(out),
        "filas;",
        len(unsupported),
        "historias retiradas por falta de respaldo:",
        unsupported,
    )


JUDGE = """Revisión de datos, sin herramientas: todo lo necesario está en este mensaje. No ejecutes comandos ni leas archivos.

Son filas para entrenar un modelo pequeño que responde preguntas sobre conversaciones pasadas. Cada fila muestra
algunos mensajes recuperados de la memoria (no la conversación completa: que falten mensajes intermedios es normal),
una pregunta posterior de la persona y la salida esperada: answer (responde y cita), insufficient (se abstiene porque
el dato no consta) o clarify (pide aclarar porque la pregunta puede aludir a dos cosas distintas). Las escribió otro
modelo. Las citas ya se comprobaron como literales.

Juzga cada fila leyendo SOLO lo que la fila muestra. La fila FALLA si ocurre cualquiera de estas cosas:
1. answer: la respuesta añade algo que los mensajes no dicen (una moneda, una hora, un lugar, que algo ya ocurrió),
   contradice un mensaje, la cita no basta para sostenerla, u otro mensaje mostrado corrige o deja sin vigencia el dato.
2. insufficient: el dato pedido sí se puede obtener de los mensajes mostrados (literal, parafraseado, traducido o
   deducible), o la abstención menciona personas, cosas o hechos que los mensajes mostrados no contienen, o sugiere un valor.
3. clarify: la pregunta no es ambigua de verdad (una palabra de la pregunta, una fecha o el contexto ya eligen un
   referente; o un mensaje descarta uno de los dos), o la aclaración no nombra los dos referentes, o añade datos sin respaldo.
4. Cualquier acción: la acción esperada no es la correcta; la pregunta o algún mensaje suenan a plantilla o a texto
   de máquina; la pregunta cambia de idioma de forma brusca respecto a cómo escribe la persona; la pregunta copia
   palabras raras de la evidencia que nadie repetiría de memoria.
La longitud del texto no cuenta. Si no puedes decidir, usa "dudoso": esas filas se descartan, así que sé estricto.

Ejemplos de fallos confirmados por un revisor humano:
- El mensaje dice «tengo $640.000 apartados» y la respuesta dice «$640.000 Chilean pesos»: falla, la moneda no consta.
- La abstención termina con «quizá su esposa la recuerde» y ningún mensaje mostrado menciona a una esposa: falla.
- La pregunta dice «la prueba de Maipú» y solo uno de los dos referentes ocurre en Maipú: falla, no es ambigua.

Devuelve SOLO líneas JSON, exactamente una por fila y en el mismo orden, sin texto alrededor. Escribe la crítica antes
del veredicto:
{"id":"<id de la fila>","critica":"<una o dos frases que citan los mensajes por su número D>","veredicto":"pasa"|"falla"|"dudoso"}

FILAS:
"""


def show(row, number=None):
    """Una fila en texto legible, para el juez y para la hoja de control humano."""
    target = row["target"]
    out = [f"## {number or row['id']}"]
    for i, m in enumerate(row["messages"], 1):
        who = "Usuario" if m["role"] == "user" else "Asistente"
        out.append(f"D{i} · {m['at'][:16]} · sesión {m['session']} · {who}: {m['content']}")
    out += [
        f"Pregunta: {row['question']}",
        f"Acción esperada: {target['action']}",
        f"Respuesta esperada: {target['answer']}",
    ]
    out += [f"Cita en D{e['message']}: «{e['quote']}»" for e in target["evidence"]]
    return "\n\n".join(out)


def judge(split, only=None, size=15):
    """A cada fila la revisan los jueces de una familia distinta a la de su autor. Solo queda la aprobada.

    Opus -> Codex; Codex -> Claude; otro autor (DeepSeek) -> los dos. Un modelo no juzga su propio texto.
    """
    found = lines(ROOT / split / "rows.jsonl")
    judges = dict(codex=codex, claude=lambda text: say(text, "sonnet"))
    own = dict(codex="gpt", claude="opus")

    def needed(row):
        return [n for n in judges if not row["writer"].startswith(own[n])]

    cache = ROOT / split / "judge"
    cache.mkdir(exist_ok=True)

    def cached(name):
        """Veredictos ya pagados de un juez, por fila, sin importar en qué lote llegaron."""
        seen = {}
        for path in cache.glob(f"{name}-*.txt"):
            for line in path.read_text().splitlines():
                try:
                    verdict = json.loads(line[line.index("{") : line.rindex("}") + 1])
                    seen[verdict["id"]] = verdict
                except (ValueError, KeyError, TypeError):
                    continue
        return seen

    def one(job):
        name, chunk = job
        key = hashlib.sha256("".join(r["id"] for r in chunk).encode()).hexdigest()[:12]
        try:
            raw = judges[name](JUDGE + "\n\n".join(map(show, chunk)))
            if '"veredicto"' in raw:  # un aviso de límite de uso no se guarda como veredicto
                (cache / f"{name}-{key}.txt").write_text(raw)
            elif "safeguards" in raw and len(chunk) > 1:
                # Un filtro del proveedor rechazó el lote entero: se reintenta fila por fila.
                for row in chunk:
                    one((name, [row]))
                return
        except (OSError, subprocess.TimeoutExpired) as e:
            print(name, "ERROR", e, flush=True)
        print(name, len(chunk), flush=True)

    jobs = []
    for name in [only] if only else judges:  # `judge full codex`: solo lanza ese juez
        seen = cached(name)
        todo = [r for r in found if name in needed(r) and r["id"] not in seen]
        jobs += [(name, todo[i : i + size]) for i in range(0, len(todo), size)]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, jobs))
    verdicts = {r["id"]: dict(id=r["id"]) for r in found}
    missing = dict(veredicto="dudoso", critica="sin veredicto")  # sin veredicto: se descarta
    for name in judges:
        seen = cached(name)
        for r in found:
            if name in needed(r):
                verdict = seen.get(r["id"], missing)
                verdicts[r["id"]][name] = dict(
                    veredicto=verdict.get("veredicto"), critica=verdict.get("critica")
                )
    write(ROOT / split / "judged.jsonl", verdicts.values())
    clean = [
        r for r in found if all(verdicts[r["id"]][n]["veredicto"] == "pasa" for n in needed(r))
    ]
    write(ROOT / split / "rows-clean.jsonl", clean)
    sample = random.Random(SPEC["seed"]).sample(clean, min(10, len(clean)))
    (ROOT / split / "control.md").write_text(
        "# Control humano: 10 filas aprobadas por los jueces\n\nEscribe en «Notas» solo si algo está mal.\n\n"
        + "\n\n".join(show(r, i) + "\n\nNotas:\n" for i, r in enumerate(sample, 1))
    )
    print(
        len(clean),
        "de",
        len(found),
        "filas aprobadas;",
        Counter(tuple(v.get(n, {}).get("veredicto") for n in judges) for v in verdicts.values()),
    )


def fingerprint(text):
    return hashlib.sha256(re.sub(r"\W+", " ", text.casefold()).strip().encode()).hexdigest()


def fingerprints(rows):
    return {
        "ids": {r["id"] for r in rows},
        "families": {r["family"] for r in rows if r.get("family")},
        "questions": {fingerprint(r.get("question", r.get("query"))) for r in rows},
        "long_messages": {
            fingerprint(m["content"])
            for r in rows
            for m in r.get("messages", r.get("history"))
            if len(m["content"]) >= 70
        },
        "contexts": {
            fingerprint(" ".join(m["content"] for m in r.get("messages", r.get("history"))))
            for r in rows
        },
    }


def build():
    """Corpus V4: historias aprobadas por los jueces más lo que se conserva del corpus anterior.

    Se retiran las plantillas sintéticas y casi todo SQuAD traducido. Ninguna familia de un corte
    comparte texto con uno de mayor prioridad (independiente > prueba > desarrollo > entrenamiento).
    """
    old = lines(Path("data/processed/slm-v3-full/train.jsonl"))
    rng = random.Random(42)
    kept = [r for r in old if r["source"] in ("original", "qaconv", "trust")]
    for source, quota in (("squad-es", 350), ("squad-es-v2", 150)):
        kept += rng.sample([r for r in old if r["source"] == source], quota)
    partitions = {
        "independent": json.loads(Path("data/interim/v3-sft-eval/input.json").read_text()),
        "test": lines(ROOT / "test/rows-clean.jsonl"),
        "development": lines(ROOT / "dev/rows-clean.jsonl"),
        "train": lines(ROOT / "full/rows-clean.jsonl") + kept,
    }
    manifest, above = {}, {}
    for split, rows in partitions.items():
        clash = set()
        for row in rows:
            mine = fingerprints([row])
            if any(mine[k] & v for k, v in above.items() if k != "families"):
                clash.add(row.get("family", row["id"]))
        rows = [r for r in rows if r.get("family", r["id"]) not in clash]
        for key, values in fingerprints(rows).items():
            above.setdefault(key, set()).update(values)
        if split == "independent":
            continue
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Identificadores repetidos en {split}")
        rng.shuffle(rows)
        write(OUT / f"{split}.jsonl", rows)
        manifest[split] = dict(
            rows=len(rows),
            families_removed_for_overlap=len(clash),
            sources=dict(Counter(r["source"] for r in rows)),
            actions=dict(Counter(r["target"]["action"] for r in rows)),
            writers=dict(Counter(r.get("writer", "anterior") for r in rows)),
            sha256=hashlib.sha256((OUT / f"{split}.jsonl").read_bytes()).hexdigest(),
        )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    dict(rows=rows, judge=judge, build=build)[command](*args)
