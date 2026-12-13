"""Diagnóstico con mensajes congelados, sin acceso a evidencia anotada al generar."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

from answer_pairs import CITATION_PATTERN, generate

from ramem.training.prepare import SYSTEM_POLICY

HERE = Path(__file__).resolve().parent
BASE = HERE / "reports/cierre-v2/resultados"
REPORT = HERE / "reports/evidencia/resultados"
RECENT = "\n\nCONVERSACIÓN RECIENTE:\n"
QUESTION = "\n\nUSUARIO:\n"


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def sources(smoke=False):
    path = BASE / ("smoke-scores.jsonl" if smoke else "scores.jsonl")
    if not smoke:
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == "f473a0e08d55ebca54765fb14520eb822a150c55c49e4903c6e4708939321892"
        )
    rows = [r for r in read(path) if r["method"] == "neutral" and "prompt" in r]
    assert len(rows) == (2 if smoke else 50)
    return rows


def documents(row):
    memory = row["prompt"][1]["content"].split(RECENT)[0].removeprefix("MEMORIA:\n")
    docs = {}
    for block in memory.split("\n\n"):
        header, date, line = block.split("\n", 2)
        label = header.split()[0][1:-1]
        role, text = line.split(": ", 1)
        assert date.startswith("Fecha: ") and role in ("Usuario", "Asistente")
        assert len(row["citations"][label]) == 1 and label not in docs
        docs[label] = (role, text)
    assert list(docs) == [f"D{i}" for i in range(1, 6)]
    return docs


def probes(rows):
    results = []
    for row in rows:
        system, user = row["prompt"]
        memory, rest = user["content"].split(RECENT)
        _recent, question = rest.split(QUESTION)
        assert question == row["query"]
        docs = documents(row)
        passage = "\n".join(f"{role}: {text}" for role, text in docs.values())
        plain = (
            f"{SYSTEM_POLICY}"
            f"\n\nEVIDENCIA:\n[D1] {passage}\n\nPREGUNTA:\n{question}\n\nRESPUESTA:\n"
        )
        labels = {k: f"D{i % 5 + 1}" for i, k in enumerate(docs, 1)}
        changed = CITATION_PATTERN.sub(lambda m, labels=labels: f"[{labels[m[1]]}]", memory)
        assert len(CITATION_PATTERN.findall(memory)) == 5
        cites = row["citations"]
        variants = [
            ("neutral", user["content"], cites),
            ("rotated", changed + RECENT + rest, {labels[k]: v for k, v in cites.items()}),
            ("no_recent", memory + RECENT + "(vacía)" + QUESTION + question, cites),
            ("plain", plain, {"D1": row["visible"]}),
        ]
        # An extra diagnostic with no evidence, never used for the candidate.
        if row["need"] == "absence":
            variants.append(
                (
                    "empty",
                    "MEMORIA:\n(sin recuerdos relevantes)"
                    + RECENT
                    + "(vacía)"
                    + QUESTION
                    + question,
                    {},
                )
            )
        for method, text, mapping in variants:
            prompt = text if method == "plain" else [system, dict(role="user", content=text)]
            results.append(dict(id=row["id"], method=method, prompt=prompt, citations=mapping))
    return results


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split()).strip(' .¿?¡!,;:«»"')


def bind(answer, docs):
    """Return a unique literal source for the complete answer, or abstain."""
    text = normalize(CITATION_PATTERN.sub(" ", answer["raw_answer"]))
    if answer["truncated"] or not text:
        return None
    pattern = re.compile(r"(?<!\w)" + re.escape(text) + r"(?!\w)")
    matches = [k for k, (_, body) in docs.items() if pattern.search(normalize(body))]
    return matches[0] if len(matches) == 1 else None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    rows = probes(sources(args.smoke))
    print("Inputs", len(rows), flush=True)
    generate(rows, "/content/weights/generator", args.output)
