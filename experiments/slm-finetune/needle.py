"""Needle 3 (paquete cactus-compute) frente al mismo contrato de evidencia.

Needle no conversa: recibe un texto y unas herramientas y devuelve una llamada.
Las tres acciones del contrato se declaran como herramientas.

Uso: python experiments/slm-finetune/needle.py probe|bench|dev|data [--name n] [--weights m.cact]
"""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from time import monotonic

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "slm-comparison"), str(HERE.parent / "v2")]
CORPUS = os.environ.get("RAMEM_CORPUS", "slm-v1")
DATA = Path("data/processed") / CORPUS
SUITES = ("competition", "contract")
TEXT = {"type": "string"}
QUOTE = {
    "type": "object",
    "properties": {"message": {"type": "integer"}, "quote": TEXT},
    "required": ["message", "quote"],
}


def tool(name, description, **properties):
    parameters = dict(type="object", properties=properties, required=list(properties))
    return dict(name=name, description=description, parameters=parameters)


TOOLS = [
    tool(
        "answer",
        "Responde con un dato que aparece en la MEMORIA y cita el mensaje que lo contiene.",
        evidence={"type": "array", "items": QUOTE},
        answer=TEXT,
    ),
    tool("insufficient", "La MEMORIA no contiene el dato que pide la PREGUNTA.", answer=TEXT),
    tool("clarify", "La PREGUNTA es ambigua y hay que pedir una aclaración.", answer=TEXT),
]


def text(row):
    """El mismo texto de usuario que reciben los otros modelos en el formato estructurado."""
    from run import tasks  # el guion de la comparación base

    fake = dict(row, suite="contract", method="fixed", prompt=None)
    return next(tasks([fake], False))[1]["prompt"][1]["content"]


def blank(row):
    """Formato del entrenamiento: sin fechas ni contexto reciente."""
    messages = [dict(m, at="") for m in row["messages"]]
    return dict(row, recent=[], citations={}, messages=messages)


def call(target):
    arguments = {k: v for k, v in target.items() if k != "action" and (v or k == "answer")}
    return dict(name=target["action"], arguments=arguments)


def contract(calls):
    """La llamada de Needle escrita como el JSON del contrato; vacío si no llamó a nada."""
    if not calls:
        return ""
    arguments = calls[0]["arguments"]
    record = dict(
        action=calls[0]["name"],
        evidence=arguments.get("evidence", []),
        answer=arguments.get("answer", ""),
    )
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))


def answers(rows, weights):
    import cactus

    agent = cactus.Cactus(tools=TOOLS, weights=weights, stateless=True, auto_date=False)
    for row in rows:
        start = monotonic()
        try:
            got = agent.complete(text(row))
            # Sin ajuste, el motor retiene las llamadas de baja confianza: se cuentan igual.
            calls, held = got["function_calls"], got.get("suppressed_calls") or []
            error = got["error_code"]
        except RuntimeError as problem:  # el texto no cabe en la ventana del modelo
            calls, held, error = [], [], str(problem)[:200]
        yield dict(
            id=row["id"],
            answer=contract(calls or held),
            held=not calls and bool(held),
            error=error,
            seconds=monotonic() - start,
        )


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(weights, start, **extra):
    return dict(
        cactus=version("cactus-compute"),
        weights=weights,
        weights_sha256=weights and sha(weights),
        corpus=CORPUS,
        commit=os.environ.get("RAMEM_COMMIT"),
        seconds=monotonic() - start,
        **extra,
    )


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def bench(out, name, weights):
    """Las 148 preguntas estructuradas de competencia y contrato."""
    rows = [r for r in read("data/processed/contexts.jsonl") if r["suite"] in SUITES]
    start = monotonic()
    got = [
        dict(g, method=r["method"], mode="structured")
        for r, g in zip(rows, answers(rows, weights), strict=True)
    ]
    write(out / f"{name}.jsonl", got)
    (out / f"{name}.json").write_text(json.dumps(record(weights, start), indent=2))
    print(name, len(got), Counter(bool(g["answer"]) for g in got), flush=True)


def data(out, name, weights):
    """El corpus en el formato de `cactus finetune`."""
    for split in ("train", "development"):
        rows = [
            dict(query=text(blank(r)), tools=TOOLS, answers=[call(r["target"])])
            for r in read(DATA / f"{split}.jsonl")
        ]
        write(out / f"{CORPUS}.{split}.jsonl", rows)
        print(split, len(rows), flush=True)


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def dev(out, name, weights, limit=None):
    rows = [blank(r) for r in read(DATA / "development.jsonl")]
    if limit:  # unas pocas de cada categoría
        seen = Counter()
        rows = [r for r in rows if (seen.update([r["category"]]) or seen[r["category"]] <= limit)]
    counts, got, start = defaultdict(Counter), [], monotonic()
    for row, answer in zip(rows, answers(rows, weights), strict=True):
        got.append(answer)
        group = counts[row["category"]]
        group["n"] += 1
        group["error"] += bool(answer["error"])
        if answer["answer"]:
            group["json"] += 1
            group["action"] += json.loads(answer["answer"])["action"] == row["target"]["action"]
            group["exact"] += json.loads(answer["answer"]) == row["target"]
    write(out / f"{name}.dev.jsonl", got)
    (out / f"{name}.dev.json").write_text(
        json.dumps(record(weights, start, counts=counts), indent=2)
    )
    print(name, "dev", {k: dict(v) for k, v in counts.items()}, flush=True)


STAGES = dict(dev=dev, bench=bench, data=data)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["probe", *STAGES])
    parser.add_argument("--name", default="needle")
    parser.add_argument("--weights")
    parser.add_argument("--out", type=Path, default=Path("result"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "probe":
        dev(args.out, args.name + "_probe", args.weights, limit=4)
    else:
        STAGES[args.stage](args.out, args.name, args.weights)
